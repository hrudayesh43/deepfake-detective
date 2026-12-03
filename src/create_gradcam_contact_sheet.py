
from pathlib import Path
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_DIR = PROJECT_ROOT / "results" / "gradcam_analysis"
OUTPUT_DIR = PROJECT_ROOT / "results" / "gradcam_analysis"

categories = [
    ("correct_real", "Correct: Real"),
    ("correct_fake", "Correct: Fake"),
    ("fake_predicted_real", "Missed Fake"),
    ("real_predicted_fake", "False Fake Alarm"),
]

columns = 3
cell_width = 600
cell_height = 230
header_height = 55

canvas_width = columns * cell_width
canvas_height = len(categories) * (cell_height + header_height)

sheet = Image.new(
    "RGB",
    (canvas_width, canvas_height),
    "white"
)

draw = ImageDraw.Draw(sheet)

for row, (folder, title) in enumerate(categories):

    folder_path = INPUT_DIR / folder

    files = sorted(folder_path.glob("*_gradcam.png"))[:3]

    y = row * (cell_height + header_height)

    draw.text(
        (15, y + 15),
        title,
        fill="black"
    )

    for col, file_path in enumerate(files):

        image = Image.open(file_path).convert("RGB")

        image.thumbnail((cell_width - 15, cell_height - 10))

        x = col * cell_width

        paste_x = x + (cell_width - image.width) // 2
        paste_y = y + header_height

        sheet.paste(image, (paste_x, paste_y))

if not any(
    (INPUT_DIR / folder).glob("*_gradcam.png")
    for folder, _ in categories
):
    raise RuntimeError("No Grad-CAM images found.")

output_path = OUTPUT_DIR / "gradcam_comparison.png"

sheet.save(output_path)

print("Contact sheet created successfully!")
print(output_path)
