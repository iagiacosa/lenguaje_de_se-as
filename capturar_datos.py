import cv2
import mediapipe as mp
import numpy as np
import csv
from mediapipe.python.solutions import hands as mp_hands

#para dibujar las manos
mp_draw = mp.solutions.drawing_utils

#red neuronal pre-entrenada. Le estamos enviando la imagen y la ia busca patrones de pixeles que coincidan con una mano
hands=mp_hands.Hands(static_image_mode=False, max_num_hands=2)

#le pedimos a la computadora que abra la camara web.
#le decimos que use el primer dispositivo de captura de video que encontremos
cap=cv2.VideoCapture(0)

print("Presiona 'q' para salir. Si presionas 'g', guardaremos los datos de la mano.")
nombre_seña=input("¿Qué letra vas a grabar ahora?")

#creamos un bucle que se repite cientos de veces por segundo
while cap.isOpened():
    #tomamos una foto instantanea de lo que ve la camara en ese microsegundo
    ret,frame=cap.read()

    if not ret: break
    #convertimos a RGB porque mediapipe trabaja mejor con colores RGB (la camara entrega la imagen en formato BGR)
    img_rgb=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results=hands.process(img_rgb)

    #mediaPipe detecta 21 puntos. Cada punto tiene una pisicion x e y. La guardamos en un arreglo
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            #aca extraemos los 21 puntos
            lista_puntos = []
            for punto in hand_landmarks.landmark:
                #guardamos x e y de cada uno de los 21 puntos
                lista_puntos.append(punto.x)
                lista_puntos.append(punto.y)

            #vemos en pantalla que estamos capturando
            cv2.putText(frame, f"Presiona 'g' para guardar {nombre_seña}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            key = cv2.waitKey(1) & 0xFF

            #si presionamos 'g', guardamos en el CSV
            if key==ord('g'):
                #abrimos el archivo en modo 'a' (append: añadir al final)
                with open('datos_señas.csv', 'a', newline='') as f:
                    writer = csv.writer(f)
                    #guardamos la etiqueta y los 42 números
                    writer.writerow([nombre_seña] + lista_puntos)
                print(f"Datos de '{nombre_seña}' guardados")

            elif key==ord('q'):
                #salimos del programa si elegimos la letra q
                cap.release()
                cv2.destroyAllWindows()
                exit()

    cv2.imshow('Capturando datos', frame)
    #esto es simplemente para salir del bucle

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows() 

