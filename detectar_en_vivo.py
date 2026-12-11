import cv2
import mediapipe as mp
import joblib
import numpy as np
import time
import warnings

warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    message=r"SymbolDatabase.GetPrototype\(\) is deprecated.*"
)

#cargamos el modelo que entrenamos
model=joblib.load('modelo_señas.pkl')

#inicializamos MediaPipe y Cámara
mp_hands=mp.solutions.hands
hands=mp_hands.Hands(max_num_hands=2)

#dibujamos la mano
mp_draw=mp.solutions.drawing_utils

#tomamos el primer dispositivo de video que aparezca
cap=cv2.VideoCapture(0)

#esto es para poder formar una oracion
letra_anterior=""
tiempo_inicio=0
oracion=""
letra_confirmada=False
TIEMPO_CONFIRMACION_SEGUNDOS=0.5

print(f"Mantén la letra {TIEMPO_CONFIRMACION_SEGUNDOS} segundos para agregarla a la oración.")

while cap.isOpened():
    ret, frame=cap.read()
    if not ret: break

    img_rgb=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results=hands.process(img_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            #extraemos los puntos
            coords=[]
            for punto in hand_landmarks.landmark:
                coords.append(punto.x)
                coords.append(punto.y)
            
            #La predicción: le pasamos los puntos al modelo
            #Convertimos la lista a un formato que el modelo entienda (array 2D)
            input_data=np.array(coords).reshape(1, -1)
            prediccion=model.predict(input_data)[0]
            
            #logica para el tiempo
            if prediccion==letra_anterior:
                #si la letra es la misma, calculamos cuánto tiempo lleva
                #si paso el tiempo de confirmación, entonces la agregamos
                if tiempo_inicio > 0 and time.time()-tiempo_inicio>=TIEMPO_CONFIRMACION_SEGUNDOS:
                    if not letra_confirmada:
                        oracion+=prediccion
                        print(f"Letra '{prediccion}' agregada. Oración actual: {oracion}")
                        letra_confirmada=True #evitamos que se agregue muchas veces
            else:
                #si la letra cambió, reiniciamos el contador
                letra_anterior=prediccion
                tiempo_inicio=time.time()
                letra_confirmada=False

            tiempo_transcurrido = int(time.time() - tiempo_inicio) if prediccion == letra_anterior and tiempo_inicio > 0 else 0

            #mostramos el resultado en pantalla
            cv2.putText(frame, f"Letra detectada: {prediccion}", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
            cv2.putText(frame, f"Confirmando: {min(tiempo_transcurrido, TIEMPO_CONFIRMACION_SEGUNDOS)}/{TIEMPO_CONFIRMACION_SEGUNDOS}s", (50, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.imshow('IA en tiempo real', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()