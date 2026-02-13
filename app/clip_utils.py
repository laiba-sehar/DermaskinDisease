# clip_utils.py
import torch
import clip
from PIL import Image

# Load CLIP once (not every time)
device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)

def compute_clip_scores(image_path, class_names):
    image = preprocess(Image.open(image_path)).unsqueeze(0).to(device)
    texts = clip.tokenize(class_names).to(device)

    with torch.no_grad():
        img_features = model.encode_image(image)
        txt_features = model.encode_text(texts)

        img_features /= img_features.norm(dim=-1, keepdim=True)
        txt_features /= txt_features.norm(dim=-1, keepdim=True)

        similarity = (img_features @ txt_features.T).squeeze(0)
        similarity = similarity.softmax(dim=0).cpu().numpy()

    # Return dictionary: {"melanoma": 0.88, "nevus": 0.12, ...}
    return {class_names[i]: float(similarity[i]) for i in range(len(class_names))}
