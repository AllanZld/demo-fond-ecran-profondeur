"""Détoure le sujet d'une image avec BiRefNet (licence MIT).

Usage : python detourer.py modele.onnx image.webp detourage.png [image2.webp detourage2.png …]

Le modèle n'est chargé qu'une fois, puis chaque image est détourée à son tour.
Chaque résultat est une image de même taille que la sienne :
  - rouge : détourage détaillé (l'image est parcourue en carrés qui se chevauchent, pour garder le détail) ;
  - vert  : détourage d'ensemble (l'image entière vue d'un coup, moins fine mais sans hésitation sur le sujet).
"""
import math
import sys
import time

import numpy as np
import onnxruntime as ort
from PIL import Image

T = 1024  # taille d'entrée du modèle
MOY = np.array([0.485, 0.456, 0.406], np.float32)
ECT = np.array([0.229, 0.224, 0.225], np.float32)


def main():
    modele, paires = sys.argv[1], sys.argv[2:]
    if not paires or len(paires) % 2:
        sys.exit(__doc__)
    session = ort.InferenceSession(modele, providers=["CPUExecutionProvider"])
    for source, sortie in zip(paires[::2], paires[1::2]):
        print(f"--- {source}", flush=True)
        traiter(session, source, sortie)


def traiter(session, source, sortie):
    image = Image.open(source).convert("RGB")
    largeur, hauteur = image.size
    entree = session.get_inputs()[0].name

    def detourer(morceau):
        x = np.asarray(morceau.resize((T, T), Image.LANCZOS), np.float32) / 255
        x = ((x - MOY) / ECT).transpose(2, 0, 1)[None]
        y = session.run(None, {entree: x})[-1][0, 0]
        a = (1 / (1 + np.exp(-y))).astype(np.float32)
        return np.asarray(Image.fromarray(a, mode="F").resize(morceau.size, Image.BILINEAR), np.float32)

    debut = time.time()
    ensemble = detourer(image)
    print(f"ensemble : {time.time() - debut:.1f} s", flush=True)

    # Carrés de la largeur de l'image, qui se chevauchent de haut en bas.
    cote = min(largeur, hauteur)
    if hauteur > largeur:
        nb = max(1, math.ceil((hauteur - cote) / (cote * 0.6) - 1e-6) + 1)
        departs = [(0, round(t * (hauteur - cote) / max(1, nb - 1))) for t in range(nb)]
    else:
        nb = max(1, math.ceil((largeur - cote) / (cote * 0.6) - 1e-6) + 1)
        departs = [(round(t * (largeur - cote) / max(1, nb - 1)), 0) for t in range(nb)]
    somme = np.zeros((hauteur, largeur), np.float32)
    poids = np.zeros((hauteur, largeur), np.float32)
    rampe = np.minimum(np.arange(cote) + 1, cote - np.arange(cote)).astype(np.float32)
    for x0, y0 in departs:
        t0 = time.time()
        a = detourer(image.crop((x0, y0, x0 + cote, y0 + cote)))
        w = rampe[:, None] if hauteur > largeur else rampe[None, :]
        w = np.broadcast_to(w, (cote, cote))
        somme[y0:y0 + cote, x0:x0 + cote] += a * w
        poids[y0:y0 + cote, x0:x0 + cote] += w
        print(f"carré {x0},{y0} : {time.time() - t0:.1f} s", flush=True)
    detail = somme / np.maximum(poids, 1e-6)

    resultat = np.zeros((hauteur, largeur, 3), np.uint8)
    resultat[..., 0] = np.round(np.clip(detail, 0, 1) * 255)
    resultat[..., 1] = np.round(np.clip(ensemble, 0, 1) * 255)
    Image.fromarray(resultat).save(sortie, optimize=True)
    print(f"total : {time.time() - debut:.1f} s, sujet détaillé {float((detail > 0.5).mean()):.1%}, sujet d'ensemble {float((ensemble > 0.5).mean()):.1%}")


if __name__ == "__main__":
    main()
