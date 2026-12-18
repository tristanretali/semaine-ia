import cv2
import time
from ultralytics import YOLO

model = YOLO("yolo11n.pt")
cap = cv2.VideoCapture(0)

# Catégories à détecter (liste vide = toutes les catégories)
categories = ["cell phone", "bottle", "laptop"]
ids = [i for i, nom in model.names.items() if nom in categories]

temps_precedent = time.time()

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    # Effectuer une prédiction YOLO (seulement sur les catégories choisies)
    result = model(frame, classes=ids or None, verbose=False)[0]

    # Récupérer l'image annotée (boîtes, catégories et scores)
    annotated = result.plot()

    # Compter les objets
    nb_objets = len(result.boxes)
    nb_personnes = sum(1 for c in result.boxes.cls if result.names[int(c)] == "person")

    # Calculer les FPS (nombre d'images par seconde)
    temps_actuel = time.time()
    fps = 1 / (temps_actuel - temps_precedent)
    temps_precedent = temps_actuel

    # Afficher les informations en haut de la fenêtre
    texte = f"Objets : {nb_objets} | Personnes : {nb_personnes} | FPS : {fps:.1f}"
    cv2.putText(annotated, texte, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    # Afficher le résultat
    cv2.imshow("YOLO - detection en direct(q pour quitter)", annotated)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
