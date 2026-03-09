import torch
from torchvision import transforms, models
from PIL import Image


class Predictor:
    def __init__(self, model_path="model.pth"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model = models.resnet18(weights=None)
        self.model.fc = torch.nn.Linear(self.model.fc.in_features, 2)

        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ])

        self.classes = ["fake", "real"]

    def predict(self, file):
        image = Image.open(file).convert("RGB")
        image = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(image)
            probs = torch.softmax(outputs, dim=1)
            conf, pred = torch.max(probs, dim=1)

        return self.classes[pred.item()], float(conf.item())