import torch
from torchvision import models
from PIL import Image
import sys
import matplotlib.pyplot as plt
from preprocess import get_eval_transforms

CLASS_NAMES = ['A+', 'A-', 'AB+', 'AB-', 'B+', 'B-', 'O+', 'O-']
MODEL_PATH = "models/best_model.pth"

if len(sys.argv) < 2:
    print("Usage: python predict.py <image_path>")
    sys.exit()

image_path = sys.argv[1]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = models.resnet18(pretrained=False)
model.fc = torch.nn.Linear(model.fc.in_features, len(CLASS_NAMES))
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()

transform = get_eval_transforms()
img = Image.open(image_path).convert("L")
input_tensor = transform(img).unsqueeze(0).to(device)

with torch.no_grad():
    output = model(input_tensor)
    pred = output.argmax(1).item()

print("Predicted Blood Group:", CLASS_NAMES[pred])

plt.imshow(img, cmap="gray")
plt.title(f"Predicted Blood Group: {CLASS_NAMES[pred]}")
plt.axis("off")
plt.show()
