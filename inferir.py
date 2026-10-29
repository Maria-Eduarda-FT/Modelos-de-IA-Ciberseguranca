"""Carrega um modelo e classifica as N primeiras instâncias do conjunto de teste.
python inferir.py {dt|nb|nn} N   N=0: só carrega o modelo"""
import json
import sys
import time

import joblib
import numpy as np

PASTA = "modelos_ransomware"
ARQUIVOS = {"dt": "arvore_decisao.joblib", "nb": "naive_bayes.joblib", "nn": "rede_neural.keras"}


def _amostrar_rss(proc, parar, fase, picos):
    """Thread auxiliar: guarda o maior RSS (bytes) visto em cada fase (0 = carga, 1 = predict)."""
    while not parar.is_set():
        picos[fase[0]] = max(picos[fase[0]], proc.memory_info().rss)
        parar.wait(0.002)


def inferir(nome, n, pasta=PASTA, metricas=False):
    if metricas:  # psutil e threading só entram aqui
        import threading
        import psutil
        proc = psutil.Process()
        mb = lambda b: b / 2**20
        m = dict(modelo=nome, carga=n, rss_inicio_mb=mb(proc.memory_info().rss))
        parar, fase, picos = threading.Event(), [0], [0, 0]
        amostrador = threading.Thread(target=_amostrar_rss, args=(proc, parar, fase, picos), daemon=True)
        amostrador.start()

    teste = np.load(f"{pasta}/teste.npz")
    X, y = teste["X"][:n], teste["y"][:n]

    t_carga = time.perf_counter()
    caminho = f"{pasta}/{ARQUIVOS[nome]}"
    if nome == "nn":
        from tensorflow import keras
        modelo = keras.models.load_model(caminho)
    else:
        modelo = joblib.load(caminho)
    if metricas:
        m["tempo_carga_ms"] = (time.perf_counter() - t_carga) * 1000
        rss_pos = proc.memory_info().rss
        m["rss_pos_carga_mb"] = mb(rss_pos)
    if n == 0:
        print(f"{nome}: modelo carregado (sem predição)")
        if metricas:
            parar.set()
            amostrador.join()
            m["rss_pico_carga_mb"] = mb(max(picos[0], rss_pos))
            print("METRICAS " + json.dumps(m))
        return

    if nome != "dt":
        X = joblib.load(f"{pasta}/scaler.joblib").transform(X)

    if metricas:
        fase[0] = 1
        threads_antes = proc.num_threads() - 1  # sem a thread amostradora
        rss_antes, ps0 = proc.memory_info().rss, proc.cpu_times()
        cpu0 = time.process_time()
    t0 = time.perf_counter()
    if nome == "nn":
        pred = (modelo.predict(X, verbose=0) > 0.5).astype(int).ravel()
    else:
        pred = modelo.predict(X)
    ms = (time.perf_counter() - t0) * 1000
    if metricas:
        cpu1, w1, ps1 = time.process_time(), time.perf_counter(), proc.cpu_times()
        rss_depois = proc.memory_info().rss
        parar.set()
        amostrador.join()
        s = w1 - t0
        cpu_ps = (ps1.user + ps1.system) - (ps0.user + ps0.system)
        m.update(rss_pico_carga_mb=mb(max(picos[0], rss_pos)), rss_antes_mb=mb(rss_antes),
                 rss_depois_mb=mb(rss_depois), rss_pico_predict_mb=mb(max(picos[1], rss_antes, rss_depois)),
                 tempo_predict_ms=ms, cpu_s=cpu1 - cpu0, cpu_pct=(cpu1 - cpu0) / s * 100,
                 cpu_psutil_s=cpu_ps, cpu_psutil_pct=cpu_ps / s * 100,
                 threads_antes=threads_antes, threads_depois=proc.num_threads())
        print("METRICAS " + json.dumps(m))
    print(f"{nome}: n={n} acertos={np.mean(pred == y):.4f} predict={ms:.2f} ms")

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--metricas"]
    if len(args) != 2 or args[0] not in ARQUIVOS:
        sys.exit(__doc__)
    inferir(args[0], int(args[1]), metricas="--metricas" in sys.argv)
