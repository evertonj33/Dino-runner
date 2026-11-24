import argparse
import json
import socket
import time
import uuid
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import cv2
import mediapipe as mp


PORTA = 50505
PEDIDO = b"DINO_RUNNER_V1"
JANELA = "Dino Runner - camera do celular"

LARGURA = 320
ALTURA = 240
FPS_PREVIA = 20
LINHA_INICIAL = ALTURA // 3

# Pontos 11 e 12 do MediaPipe Pose: ombros esquerdo e direito.
PONTOS_DO_SALTO = (11, 12)

OSSOS = (
    (11, 12), (11, 23), (12, 24), (23, 24),
    (11, 13), (13, 15), (12, 14), (14, 16),
    (23, 25), (25, 27), (27, 29), (29, 31),
    (24, 26), (26, 28), (28, 30), (30, 32),
)


class DetectorCorporal:
    def __init__(self):
        self.linha = LINHA_INICIAL
        self.rearmar()

    def rearmar(self):
        self.pronta = False
        self.armado = False
        self.quadros_abaixo = 0

    def mover_linha(self, pixels):
        self.linha = max(1, min(ALTURA - 3, self.linha + pixels))
        self.rearmar()

    def atualizar(self, corpo):
        if not all(indice in corpo for indice in PONTOS_DO_SALTO):
            self.rearmar()
            return False, "Mostre os dois ombros."

        esquerdo, direito = (corpo[i][1] for i in PONTOS_DO_SALTO)
        self.pronta = True

        # Na imagem, Y aumenta para baixo. Uma margem de dois pixels
        # evita rearmar o salto quando os ombros oscilam na linha.
        if min(esquerdo, direito) >= self.linha + 2:
            self.quadros_abaixo += 1
            if self.quadros_abaixo >= 2:
                self.armado = True
        else:
            self.quadros_abaixo = 0

        if self.armado and max(esquerdo, direito) < self.linha:
            self.armado = False
            return True, "PULO DETECTADO!"

        if self.armado:
            return False, "PRONTO! Pule acima da linha."

        return False, "Deixe os ombros abaixo da linha."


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
    # A linha é desenhada inclusive quando o MediaPipe não vê ninguém.
    cv2.line(imagem, (0, linha), (LARGURA - 1, linha), (0, 235, 255), 1)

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
        "W/S: linha | R: reset | B: luz | Q: sair",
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
    numero_pulo = 0
    numero_pacote = 0

    corpo = {}
    mensagem = "Mostre os dois ombros."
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

            # Mostra a primeira imagem com a linha antes de carregar o detector.
            cv2.namedWindow(JANELA, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(JANELA, 640, 610)

            inicial = cv2.flip(cv2.resize(primeira, (LARGURA, ALTURA)), 1)
            mostrar_previa(inicial, {}, detector.linha, "Carregando detector...", 0, False)

            if (cv2.waitKey(1) & 0xFF) in (27, ord("q"), ord("Q")):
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

            print(f"Detector ativo: até {args.fps} análises por segundo.", flush=True)
            print("Ajuste a linha um pouco acima dos ombros com W e S.", flush=True)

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
                        detector.rearmar()
                        descartar_resultado = True
                        corpo = {}
                        ultimo_pulo = -10.0
                        proxima_analise = 0.0

                    cliente = origem
                    ultimo_contato = time.monotonic()

                # A análise pode terminar enquanto o DroidCam lê outro quadro.
                pendentes = [leitura] if analise is None else [leitura, analise]
                wait(pendentes, timeout=0.05, return_when=FIRST_COMPLETED)

                agora = time.monotonic()
                pulou = False

                if analise is not None and analise.done():
                    pontos = analise.result()
                    analise = None

                    if not descartar_resultado:
                        corpo = pontos
                        pulou, mensagem = detector.atualizar(corpo)

                        if pulou:
                            numero_pulo += 1
                            ultimo_pulo = agora

                conectado = cliente is not None and agora - ultimo_contato < 4

                # Envia o pulo ao jogo antes de desenhar a prévia.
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
                        imagem, corpo, detector.linha, aviso,
                        numero_pulo, conectado,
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
                        detector.mover_linha(LINHA_INICIAL - detector.linha)
                        descartar_resultado = True
                    elif tecla in (ord("b"), ord("B")):
                        leitor.submit(captura.set, cv2.CAP_PROP_SETTINGS, 1)
                        detector.rearmar()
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
