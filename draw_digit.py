import tkinter as tk
import torch
from torchvision import transforms
from models.cnn_model import SimpleCNN
from PIL import Image, ImageDraw
from PIL import ImageOps
# Load trained model
model = SimpleCNN()

model.load_state_dict(
    torch.load("global_model.pth")
)

model.eval()

# Create window
root = tk.Tk()
root.title("Draw a Digit")

# Create canvas
canvas = tk.Canvas(
    root,
    width=280,
    height=280,
    bg="white"
)
canvas.pack()

# Create image for saving
image = Image.new("L", (280, 280), "white")
draw_image = ImageDraw.Draw(image)


# Draw with mouse
def draw(event):

    x = event.x
    y = event.y

    # Draw on canvas
    canvas.create_oval(
        x-8, y-8,
        x+8, y+8,
        fill="black",
        outline="black"
    )

    # Draw on image
    draw_image.ellipse(
        (x-8, y-8, x+8, y+8),
        fill="black"
    )


# Clear canvas
def clear_canvas():

    canvas.delete("all")

    global image, draw_image

    image = Image.new("L", (280, 280), "white")

    draw_image = ImageDraw.Draw(image)


# Save image
def predict():

    # Save image
    image.save("digit.png")

    # Resize to MNIST size
    from PIL import ImageOps

    img = ImageOps.invert(image)

    bbox = img.getbbox()

    img = img.crop(bbox)

    img = img.resize((20, 20))

    new_img = Image.new("L", (28, 28), 0)

    new_img.paste(img, (4, 4))

    img = new_img
    import matplotlib.pyplot as plt

    plt.figure()
    plt.imshow(img, cmap="gray")
    plt.title("Image Seen By Model")
    plt.show()

    # Convert to tensor
    transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])
    import matplotlib.pyplot as plt

    tensor = transform(img)

    # Add batch dimension
    tensor = tensor.unsqueeze(0)

    # Predict
    with torch.no_grad():

        output = model(tensor)

        _, prediction = torch.max(output, 1)

    result_label.config(
    text=f"Prediction = {prediction.item()}"
)

# Mouse binding
canvas.bind("<B1-Motion>", draw)

# Buttons
clear_button = tk.Button(
    root,
    text="Clear",
    command=clear_canvas
)
clear_button.pack()

predict_button = tk.Button(
    root,
    text="Predict",
    command=predict
)
predict_button.pack()
result_label = tk.Label(
    root,
    text="Prediction = ?",
    font=("Arial", 20)
)

result_label.pack()
root.mainloop()
