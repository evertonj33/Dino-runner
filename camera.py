import argparse
import json
import socket
import time
import uuid
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from statistics import median

import cv2
import mediapipe as mp


PORTA = 50505
PEDIDO = b"DINO_RUNNER_V1"
JANELA = "Dino Runner - camera do celular"

LARGURA = 320
ALTURA = 240
FPS_PREVIA = 20

# Tornozelos esquerdo e direito no MediaPipe Pose.
PONTOS_DO_SALTO = (27, 28)

OSSOS = (
    (11, 12), (11, 23), (12, 24), (23, 24),
    (11, 13), (13, 15), (12, 14), (14, 16),
    (23, 25), (25, 27), (27, 29), (29, 31),
    (24, 26), (26, 28), (28, 30), (30, 32),
)


class DetectorCorporal:
    def __init__(self):
        self.recalibrar()

    def recalibrar(self):
        self.linha = None
        self.amostras = deque()
        self.pronta = False
        self.armado = False
        self.quadros_no_chao = 0

    def mover_linha(self, pixels):
        if self.linha is not None:
            self.linha = max(1, min(ALTURA - 3, self.linha + pixels))
            self.armado = False
            self.quadros_no_chao = 0

    def atualizar(self, corpo, agora):
        if not all(indice in corpo for indice in PONTOS_DO_SALTO):
            self.pronta = False
            self.armado = False
            self.quadros_no_chao = 0
            self.amostras.clear()
            return False, "Mostre os dois tornozelos."

        esquerdo, direito = (corpo[i][1] for i in PONTOS_DO_SALTO)

        if self.linha is None:
            self.amostras.append((agora, esquerdo, direito))

            while agora - self.amostras[0][0] > 1.25:
                self.amostras.popleft()

            tempo_parado = agora - self.amostras[0][0]
            if len(self.amostras) < 5 or tempo_parado < 0.8:
                return False, "Fique parado para calibrar."

            _, esquerdos, direitos = zip(*self.amostras)

            if max(esquerdos) - min(esquerdos) > 4:
                return False, "Mantenha os dois pes parados."
            if max(direitos) - min(direitos) > 4:
                return False, "Mantenha os dois pes parados."

            repouso = min(median(esquerdos), median(direitos))
            self.linha = max(1, round(repouso) - 4)
            self.amostras.clear()

        self.pronta = True

        # Na imagem, Y aumenta para baixo. Dois quadros abaixo
        # da linha preparam o detector para o próximo salto.
        if min(esquerdo, direito) >= self.linha + 2:
            self.quadros_no_chao += 1
            if self.quadros_no_chao >= 2:
                self.armado = True
        else:
            self.quadros_no_chao = 0

        # Basta o primeiro quadro com os dois tornozelos acima.
        if self.armado and max(esquerdo, direito) < self.linha:
            self.armado = False
            return True, "PULO DETECTADO!"

        if self.armado:
            return False, "PRONTO! Pule acima da linha."

        return False, "Volte com os dois pes ao chao."


def localizar_corpo(resultado):
    if resultado.pose_landmarks is None:
        return {}

    return {
        indice: (ponto.x * LARGURA, ponto.y * ALTURA)
        for indice, ponto in enumerate(resultado.pose_landmarks.landmark)
        if ponto.visibility >= 0.6 and 0 < ponto.x < 1 and 0 < ponto.y < 1
    }


def analisar_quadro(pose, imagem):
    rgb = cv2.cvtColor(imagem, cv2.COLOR_BGR2RGB)
    rgb.flags.writeable = False
    return localizar_corpo(pose.process(rgb))


def mostrar_previa(imagem, corpo, linha, mensagem, total, conectado):
    if linha is not None:
        cv2.line(
            imagem,
            (0, linha),
            (LARGURA - 1, linha),
            (0, 235, 255),
            1,
        )

    pontos = {
        indice: (round(x), round(y))
        for indice, (x, y) in corpo.items()
    }

    for inicio, fim in OSSOS:
        if inicio in pontos and fim in pontos:
            cv2.line(imagem, pontos[inicio], pontos[fim], (80, 220, 110), 1)

    for indice in PONTOS_DO_SALTO:
        if indice in pontos:
            cv2.circle(imagem, pontos[indice], 2, (0, 235, 255), -1)

    painel = cv2.copyMakeBorder(
        imagem,
        65, 0, 0, 0,
        cv2.BORDER_CONSTANT,
        value=(30, 44, 36),
    )

    estado = "Jogo conectado" if conectado else "Aguardando jogo"
    linhas = (
        mensagem,
        f"{estado} | Pulos: {total}",
        "W/S: linha | R: calibrar | B: luz | Q: sair",
    )

    for indice, texto in enumerate(linhas):
        cv2.putText(
            painel,
            texto,
            (6, 17 + indice * 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            (190, 240, 200),
            1,
            cv2.LINE_AA,
        )

    cv2.imshow(JANELA, painel)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=1)
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()

    if not 6 <= args.fps <= 60:
        parser.error("Use um valor de --fps entre 6 e 60.")

    cv2.setNumThreads(1)

    detector = DetectorCorporal()
    sessao = uuid.uuid4().hex
    intervalo_analise = 1.0 / args.fps

    cliente = None
    ultimo_contato = -10.0
    ultimo_envio = -10.0
    ultimo_pulo = -10.0
    proxima_analise = 0.0
    proxima_previa = 0.0
    instante_quadro = 0.0
    numero_pulo = 0
    numero_pacote = 0

    corpo = {}
    mensagem = "Mostre os dois tornozelos."
    captura = None
    pose = None
    analise = None
    descartar_resultado = False

    with (
        socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as rede,
        ThreadPoolExecutor(max_workers=1) as executor,
        ThreadPoolExecutor(max_workers=1) as leitor,
    ):
        try:
            try:
                rede.bind(("0.0.0.0", PORTA))
            except OSError as erro:
                print(f"Não consegui abrir a porta UDP {PORTA}: {erro}")
                print("Feche o outro detector, se estiver aberto.")
                return

            rede.setblocking(False)

            print(f"Abrindo câmera {args.camera} com CAP_MSMF...", flush=True)
            captura = cv2.VideoCapture(args.camera, cv2.CAP_MSMF)

            if not captura.isOpened():
                print("Não consegui abrir a câmera. Confira o DroidCam e o índice.")
                return

            captura.set(cv2.CAP_PROP_FPS, args.fps)
            sucesso, primeira = captura.read()

            if not sucesso or primeira is None:
                print("A câmera abriu, mas não enviou imagem.")
                return

            print("Imagem recebida. Carregando MediaPipe Pose...", flush=True)
            pose = executor.submit(
                mp.solutions.pose.Pose,
                static_image_mode=False,
                model_complexity=1,
                smooth_landmarks=False,
                enable_segmentation=False,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            ).result()

            cv2.namedWindow(JANELA, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(JANELA, 640, 610)

            print(f"Detector ativo: até {args.fps} análises por segundo.", flush=True)
            print("Fique parado com os dois tornozelos visíveis.", flush=True)

            leitura = leitor.submit(captura.read)

            while True:
                while True:
                    try:
                        dados, origem = rede.recvfrom(128)
                    except (BlockingIOError, ConnectionResetError):
                        break

                    if dados != PEDIDO:
                        continue

                    if origem != cliente:
                        print(f"Jogo conectado: {origem[0]}", flush=True)
                        detector.recalibrar()
                        descartar_resultado = True
                        corpo = {}
                        ultimo_pulo = -10.0
                        proxima_analise = 0.0

                    cliente = origem
                    ultimo_contato = time.monotonic()

                # A conclusão da análise acorda o laço mesmo que o
                # DroidCam ainda esteja capturando a próxima imagem.
                pendentes = [leitura] if analise is None else [leitura, analise]
                wait(pendentes, timeout=0.05, return_when=FIRST_COMPLETED)

                agora = time.monotonic()
                pulou = False

                if analise is not None and analise.done():
                    pontos = analise.result()
                    analise = None

                    if not descartar_resultado:
                        corpo = pontos
                        pulou, mensagem = detector.atualizar(corpo, instante_quadro)

                        if pulou:
                            numero_pulo += 1
                            ultimo_pulo = agora

                conectado = cliente is not None and agora - ultimo_contato < 4

                # O salto dispara um pacote imediatamente.
                if conectado and (pulou or agora - ultimo_envio >= 0.08):
                    numero_pacote += 1
                    pacote = {
                        "sessao": sessao,
                        "pacote": numero_pacote,
                        "pulo": numero_pulo,
                        "recente": agora - ultimo_pulo < 0.3,
                        "pronta": detector.pronta,
                        "status": mensagem,
                    }

                    try:
                        rede.sendto(json.dumps(pacote).encode("utf-8"), cliente)
                    except OSError:
                        cliente = None
                        conectado = False

                    ultimo_envio = agora

                if pulou:
                    print(f"PULO DETECTADO! Total: {numero_pulo}", flush=True)

                if not leitura.done():
                    continue

                sucesso, frame = leitura.result()
                if not sucesso or frame is None:
                    print("O DroidCam parou de enviar imagens.")
                    break

                leitura = leitor.submit(captura.read)

                analisar = analise is None and agora >= proxima_analise
                desenhar = agora >= proxima_previa

                if analisar or desenhar:
                    imagem = cv2.resize(
                        frame,
                        (LARGURA, ALTURA),
                        interpolation=cv2.INTER_AREA,
                    )
                    imagem = cv2.flip(imagem, 1)

                if analisar:
                    proxima_analise = max(
                        proxima_analise + intervalo_analise,
                        agora,
                    )
                    instante_quadro = agora
                    descartar_resultado = False

                    quadro_analise = imagem.copy() if desenhar else imagem
                    analise = executor.submit(analisar_quadro, pose, quadro_analise)

                if desenhar:
                    proxima_previa = max(
                        proxima_previa + 1.0 / FPS_PREVIA,
                        agora,
                    )

                    aviso = (
                        "PULO DETECTADO!"
                        if agora - ultimo_pulo < 0.35
                        else mensagem
                    )

                    mostrar_previa(
                        imagem,
                        corpo,
                        detector.linha,
                        aviso,
                        numero_pulo,
                        conectado,
                    )

                    tecla = cv2.waitKey(1) & 0xFF
                    if tecla in (27, ord("q"), ord("Q")):
                        break
                    elif tecla in (ord("w"), ord("W")):
                        detector.mover_linha(-1)
                        descartar_resultado = True
                    elif tecla in (ord("s"), ord("S")):
                        detector.mover_linha(1)
                        descartar_resultado = True
                    elif tecla in (ord("r"), ord("R")):
                        detector.recalibrar()
                        descartar_resultado = True
                    elif tecla in (ord("b"), ord("B")):
                        leitor.submit(captura.set, cv2.CAP_PROP_SETTINGS, 1)
                        detector.recalibrar()
                        descartar_resultado = True

                    if cv2.getWindowProperty(JANELA, cv2.WND_PROP_VISIBLE) < 1:
                        break

        except KeyboardInterrupt:
            pass
        finally:
            if captura is not None:
                leitor.submit(captura.release).result()
            if pose is not None:
                executor.submit(pose.close).result()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
