import cv2
cap = cv2.VideoCapture(0) #memperbolehkan cv2 mengambil gambar
print(cap.get(3), cap.get(4))
w = cap.get(3)
h = cap.get(4)

a_w = 224/w
a_h = 224/h

while True:
    ret, frame = cap.read() #return gambar yang diambil oleh opencv 
    if ret == True:
        frame_to_clf = cv2.resize(frame, None, fx= a_w, fy = a_h)
        cv2.imshow("prediction", frame_to_clf) #menampilkan gambar
        
    if cv2.waitKey(1) & 0xFF == ord('q'): #close window tekan "q"
        break
        
cap.release()
cv2.destroyAllWindows()