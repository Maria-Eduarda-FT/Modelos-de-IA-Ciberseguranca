"""salva tudo em modelos_ransomware/"""
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


PASTA = "modelos_ransomware"
SEED = 42

def carregar(dados="DatasetPersonalizado.csv", classes="Class_ransomware.csv"):
    X = pd.read_csv(dados).select_dtypes(include=[np.number])
    X = X.fillna(X.mean()).values
    y = pd.read_csv(classes)["Class"].values
    return train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)

def treinar_arvore(X, y):
    grade = {"max_depth": [5, 10, 15, 20, None], "min_samples_split": [2, 5, 10, 20],
             "min_samples_leaf": [1, 2, 5, 10], "max_features": ["sqrt", "log2", None]}
    gs = GridSearchCV(DecisionTreeClassifier(random_state=SEED), grade, cv=5, scoring="f1", n_jobs=-1)
    gs.fit(X, y)
    print(f"Árvore: {gs.best_params_} | F1 CV = {gs.best_score_:.4f}")
    return gs.best_estimator_

def treinar_naive_bayes(X, y):
    candidatos = [GaussianNB(), GaussianNB(var_smoothing=1e-8)]
    scores = [cross_val_score(m, X, y, cv=5, scoring="f1").mean() for m in candidatos]
    melhor = candidatos[int(np.argmax(scores))]
    print(f"Naive Bayes: var_smoothing={melhor.var_smoothing} | F1 CV = {max(scores):.4f}")
    return melhor.fit(X, y)

def treinar_rede(X, y):
    import tensorflow as tf
    from tensorflow.keras import Sequential, layers
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    from tensorflow.keras.optimizers import Adam

    tf.keras.utils.set_random_seed(SEED)
    init = "random_uniform"
    modelo = Sequential([
        layers.Input(shape=(X.shape[1],)),
        layers.Dense(128, activation="relu", kernel_initializer=init), layers.Dropout(0.3),
        layers.Dense(64, activation="relu", kernel_initializer=init), layers.Dropout(0.3),
        layers.Dense(32, activation="relu", kernel_initializer=init), layers.Dropout(0.2),
        layers.Dense(1, activation="sigmoid"),
    ])
    modelo.compile(optimizer=Adam(learning_rate=0.001), loss="binary_crossentropy",
                   metrics=["binary_accuracy"])
    modelo.fit(X, y, batch_size=32, epochs=100, validation_split=0.2, verbose=2, callbacks=[
        EarlyStopping(monitor="val_loss", patience=20, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=10, min_lr=0.0001)])
    return modelo

def avaliar(dt, nb, nn, X_te, Xs_te, y_te):
    """Métricas preditivas -> resultados/metricas_preditivas.csv, predicoes.csv, hiperparametros.csv"""
    prob = {"Árvore": dt.predict_proba(X_te)[:, 1], "Naive Bayes": nb.predict_proba(Xs_te)[:, 1],
            "Rede Neural": nn.predict(Xs_te, verbose=0).ravel()}
    pred = {"Árvore": dt.predict(X_te), "Naive Bayes": nb.predict(Xs_te),
            "Rede Neural": (prob["Rede Neural"] > 0.5).astype(int)}
    linhas = []
    for nome, p in pred.items():
        tn, fp, fn, tp = confusion_matrix(y_te, p).ravel()
        linhas.append(dict(modelo=nome, acuracia=accuracy_score(y_te, p), precisao=precision_score(y_te, p),
                           recall=recall_score(y_te, p), f1=f1_score(y_te, p),
                           roc_auc=roc_auc_score(y_te, prob[nome]), tn=tn, fp=fp, fn=fn, tp=tp))
    os.makedirs("resultados", exist_ok=True)
    met = pd.DataFrame(linhas)
    met.to_csv("resultados/metricas_preditivas.csv", index=False)
    pd.DataFrame({"y": y_te, "prob_dt": prob["Árvore"], "prob_nb": prob["Naive Bayes"],
                  "prob_nn": prob["Rede Neural"], "pred_dt": pred["Árvore"], "pred_nb": pred["Naive Bayes"],
                  "pred_nn": pred["Rede Neural"]}).to_csv("resultados/predicoes.csv", index=False)
    hp = {f"dt_{k}": v for k, v in dt.get_params().items()
          if k in ("max_depth", "min_samples_split", "min_samples_leaf", "max_features")}
    hp |= {"nb_var_smoothing": nb.var_smoothing, "nn_parametros": nn.count_params()}
    pd.Series(hp, name="valor").to_csv("resultados/hiperparametros.csv")
    print("\nResultado no conjunto de teste (classe positiva = Ransomware):")
    print(met.round(4).to_string(index=False))

def avaliar_salvos(pasta=PASTA):
    """Reavalia os modelos já salvos, sem retreinar"""
    from tensorflow import keras
    t = np.load(f"{pasta}/teste.npz")
    X, y = t["X"], t["y"]
    Xs = joblib.load(f"{pasta}/scaler.joblib").transform(X)
    avaliar(joblib.load(f"{pasta}/arvore_decisao.joblib"), joblib.load(f"{pasta}/naive_bayes.joblib"),
            keras.models.load_model(f"{pasta}/rede_neural.keras"), X, Xs, y)

def treinar(pasta=PASTA):
    X_tr, X_te, y_tr, y_te = carregar()
    scaler = StandardScaler().fit(X_tr)
    Xs_tr, Xs_te = scaler.transform(X_tr), scaler.transform(X_te)
    print(f"Treino/teste: {len(X_tr)}/{len(X_te)} | features: {X_tr.shape[1]}")

    dt = treinar_arvore(X_tr, y_tr)           # árvore usa dados sem normalizar
    nb = treinar_naive_bayes(Xs_tr, y_tr)     # NB e rede usam dados normalizados
    nn = treinar_rede(Xs_tr, y_tr)

    os.makedirs(pasta, exist_ok=True)
    joblib.dump(dt, f"{pasta}/arvore_decisao.joblib")
    joblib.dump(nb, f"{pasta}/naive_bayes.joblib")
    nn.save(f"{pasta}/rede_neural.keras")
    joblib.dump(scaler, f"{pasta}/scaler.joblib")
    np.savez(f"{pasta}/teste.npz", X=X_te, y=y_te)  # conjunto de teste (sem normalizar)

    avaliar(dt, nb, nn, X_te, Xs_te, y_te)
    print(f"Modelos salvos em {pasta}/")

if __name__ == "__main__":
    import sys
    avaliar_salvos() if "--avaliar" in sys.argv else treinar()