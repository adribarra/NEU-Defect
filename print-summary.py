from torchinfo import summary

from model_neu import IMG_SIZE, Net

model = Net()
summary(model, input_size=(1, 1, IMG_SIZE, IMG_SIZE))
