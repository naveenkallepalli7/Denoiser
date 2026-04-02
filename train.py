import numpy as np
from numpy import genfromtxt
from tensorflow.keras.utils import to_categorical
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Conv2D, MaxPooling2D, Flatten, Dropout

x_train = genfromtxt('train_data.csv', delimiter=',')
y_train = genfromtxt('train_labels.csv', delimiter=',')

x_test = genfromtxt('test_data.csv', delimiter=',')
y_test = genfromtxt('test_labels.csv', delimiter=',')

y_train = to_categorical(y_train, num_classes=11)
y_test = to_categorical(y_test, num_classes=11)

x_train = x_train.reshape(x_train.shape[0], 116, 1, 1)
x_test = x_test.reshape(x_test.shape[0], 116, 1, 1)

model = Sequential()

model.add(Conv2D(64, (3,1), activation='relu', input_shape=(116,1,1)))
model.add(MaxPooling2D((2,1)))

model.add(Conv2D(128, (3,1), activation='relu'))
model.add(MaxPooling2D((2,1)))

model.add(Dropout(0.3))
model.add(Flatten())

model.add(Dense(256, activation='relu'))
model.add(Dropout(0.3))

model.add(Dense(128, activation='relu'))
model.add(Dropout(0.3))

model.add(Dense(11, activation='softmax'))

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

model.fit(x_train, y_train, epochs=30, batch_size=32, validation_data=(x_test, y_test))

model.save("model.h5")

print("✅ Model Saved")