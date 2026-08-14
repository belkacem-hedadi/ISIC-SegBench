import torch
from model import ScaleFusionNet
import cv2
import argparse
from torchvision import transforms

def predict(image_path, year=2018, root='./ISIC2018'):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ScaleFusionNet().to(device)
    model_path = f'work_dirs/model_isic{year}/best_model.pth'
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        pred = model(image)
    pred = torch.sigmoid(pred)
    pred = (pred > 0.5).float().squeeze().cpu().numpy()
    return pred

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--image_path', type=str, required=True)
    parser.add_argument('--year', type=int, default=2018, choices=[2016,2017,2018])
    parser.add_argument('--root', type=str, default='./ISIC2018')
    args = parser.parse_args()
    pred = predict(args.image_path, args.year, args.root)
    print("Prediction shape:", pred.shape)