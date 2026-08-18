# international_workshop
# YOLO Object Detection & Counter with Streamlit

A simple web application built with **Python**, **Streamlit**, and **YOLO** for detecting objects from an uploaded image.

The application can:

* Upload an image from the user.
* Detect objects using YOLO.
* Display bounding boxes and object labels.
* Count the total number of detected objects.
* Count how many different object types are detected.
* Identify the most frequently detected object.
* Calculate the percentage of each object type.
* Display detection results in tables and charts.

---

## 1. Project Overview

This project demonstrates how Artificial Intelligence can be integrated into a simple Python web application.

The workflow of the application is:

```text
User Uploads Image
        ↓
Streamlit Reads Image
        ↓
YOLO Detects Objects
        ↓
Object Classes Are Extracted
        ↓
Objects Are Counted
        ↓
Statistics Are Calculated
        ↓
Results Are Displayed
```

This application is suitable for learning about:

* Artificial Intelligence
* Computer Vision
* Object Detection
* YOLO
* Python
* Streamlit
* Basic Data Analysis

---

## 2. Features

### Image Upload

Users can upload images in the following formats:

```text
JPG
JPEG
PNG
WEBP
```

### YOLO Object Detection

The application uses a pretrained YOLO model to detect objects.

Example objects that can be detected include:

```text
Person
Car
Motorcycle
Bus
Truck
Dog
Cat
Bottle
Chair
Laptop
Cell Phone
Backpack
```

The available classes depend on the YOLO model being used.

### Bounding Box Visualization

Every detected object is displayed with:

* Bounding box
* Object class
* Confidence score

### Object Counting

For example, if YOLO detects:

```text
Person
Person
Person
Car
Car
Motorcycle
```

The application calculates:

```text
Total Objects: 6

Different Object Types: 3
```

The object distribution is:

| Object     | Count | Percentage |
| ---------- | ----: | ---------: |
| Person     |     3 |     50.00% |
| Car        |     2 |     33.33% |
| Motorcycle |     1 |     16.67% |

### Dashboard Statistics

The application displays four main statistics:

```text
Total Objects
Different Object Types
Most Common Object
Most Common Count
```

### Object Distribution Chart

A bar chart is displayed to visualize the number of objects detected for each class.

---

## 3. Technologies Used

This project uses:

* Python
* Streamlit
* Ultralytics YOLO
* Pillow
* Pandas
* NumPy

---

## 4. Project Structure

Create a project folder with the following structure:

```text
streamlit_yolo_app/
│
├── app.py
├── requirements.txt
└── README.md
```

### app.py

Contains the main Streamlit application.

### requirements.txt

Contains all Python libraries required by the application.

### README.md

Contains documentation and instructions for running the application.

---

## 5. Requirements

Make sure Python is installed on your computer.

Recommended Python version:

```text
Python 3.10+
```

Check your Python version using:

```bash
python --version
```

or:

```bash
python3 --version
```

---

## 6. Installation

Open Terminal, Command Prompt, or PowerShell.

Navigate to the project folder:

```bash
cd streamlit_yolo_app
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

---

## 7. requirements.txt

Create a file named:

```text
requirements.txt
```

Add the following:

```text
streamlit
ultralytics
pillow
pandas
numpy
```

Then install the dependencies:

```bash
pip install -r requirements.txt
```

---

## 8. Running the Application

Run the Streamlit application using:

```bash
streamlit run app.py
```

After running the command, Streamlit usually opens automatically in your browser.

The default address is:

```text
http://localhost:8501
```

If the browser does not open automatically, copy the address shown in the terminal and open it manually.

---

## 9. How to Use the Application

### Step 1 — Start the Application

Run:

```bash
streamlit run app.py
```

### Step 2 — Upload an Image

Click:

```text
Browse files
```

Select an image from your computer.

### Step 3 — Adjust Confidence Threshold

Use the confidence slider in the sidebar.

For example:

```text
0.25
0.35
0.50
0.70
```

A lower threshold may detect more objects but may also produce false detections.

A higher threshold produces more selective detections.

### Step 4 — View Detection Result

The application displays:

```text
Original Image
```

and:

```text
Detection Result
```

The detection result contains YOLO bounding boxes and class labels.

### Step 5 — View Statistics

The application calculates:

```text
Total Objects
Different Object Types
Most Common Object
Most Common Count
```

### Step 6 — View Object Distribution

The application shows:

* Object count table
* Percentage calculation
* Bar chart
* Individual detection results

---

## 10. How Object Counting Works

YOLO produces a class ID for every detected object.

For example:

```python
class_ids = boxes.cls.cpu().numpy().astype(int)
```

The class IDs are converted into object names:

```python
detected_objects = []

for class_id in class_ids:
    object_name = class_names[class_id]
    detected_objects.append(object_name)
```

An example result might be:

```python
[
    "person",
    "person",
    "car",
    "car",
    "car",
    "motorcycle"
]
```

The total number of detected objects is calculated using:

```python
total_objects = len(detection_df)
```

Result:

```text
6
```

The number of different object types is calculated using:

```python
different_types = detection_df["Object"].nunique()
```

Result:

```text
3
```

because the detected classes are:

```text
Person
Car
Motorcycle
```

---

## 11. Counting Each Object Type

Pandas is used to calculate how many objects belong to each class.

```python
object_counts = (
    detection_df["Object"]
    .value_counts()
    .reset_index()
)
```

Example result:

```text
Object       Count
car          3
person       2
motorcycle   1
```

---

## 12. Percentage Calculation

The percentage of every object class is calculated using:

```python
object_counts["Percentage"] = (
    object_counts["Count"]
    / total_objects
    * 100
).round(2)
```

The mathematical formula is:

```text
Object Percentage =
Number of Objects in Class
--------------------------- × 100%
Total Detected Objects
```

For example:

```text
Person = 3
Total Objects = 6
```

Then:

```text
3 / 6 × 100 = 50%
```

---

## 13. YOLO Model

The application loads a pretrained YOLO model using:

```python
from ultralytics import YOLO
```

Then:

```python
model = YOLO("yolo26n.pt")
```

The lightweight model is suitable for demonstrations because it is relatively fast.

The model may automatically download when the application is executed for the first time.

---

## 14. Using a Custom YOLO Model

You can also use your own trained YOLO model.

For example, suppose your model is:

```text
best.pt
```

Place it inside the project folder:

```text
streamlit_yolo_app/
│
├── app.py
├── best.pt
├── requirements.txt
└── README.md
```

Change:

```python
model = YOLO("yolo26n.pt")
```

to:

```python
model = YOLO("best.pt")
```

The application will then use your custom detection model.

---

## 15. Example Application

Suppose the user uploads a street image.

YOLO detects:

```text
5 Person
3 Car
2 Motorcycle
1 Bus
```

The application calculates:

```text
Total Objects = 11
```

Different object types:

```text
4
```

The most common object:

```text
Person
```

The percentage calculation is:

```text
Person
5 / 11 × 100 = 45.45%

Car
3 / 11 × 100 = 27.27%

Motorcycle
2 / 11 × 100 = 18.18%

Bus
1 / 11 × 100 = 9.09%
```

---

## 16. Application Workflow

The complete system architecture is:

```text
                USER
                  │
                  ▼
          Upload Image
                  │
                  ▼
             STREAMLIT
                  │
                  ▼
             PIL IMAGE
                  │
                  ▼
              NUMPY
                  │
                  ▼
                YOLO
                  │
                  ▼
        Object Detection Result
                  │
         ┌────────┴────────┐
         ▼                 ▼
    Bounding Box       Class Data
         │                 │
         ▼                 ▼
    Show Image         PANDAS
                           │
                           ▼
                    Count Objects
                           │
                           ▼
                  Calculate Statistics
                           │
                           ▼
                  Streamlit Dashboard
```

---

## 17. Possible Future Development

This application can be expanded with additional features.

### Webcam Detection

Use a webcam for real-time object detection.

### Video Detection

Allow users to upload MP4 videos.

### Object Tracking

Track the same object across multiple video frames.

### Download Results

Allow users to download detection data as:

```text
CSV
Excel
JSON
```

### Custom Dataset

Train YOLO to detect specific objects such as:

```text
Fruit
Waste
Animals
Vehicles
Plant diseases
Safety equipment
Construction objects
Industrial equipment
```

### Object Density Analysis

Calculate how many objects appear within specific image areas.

### Automatic Reports

Generate automatic detection reports.

### Database Integration

Save detection results to databases such as:

```text
MySQL
PostgreSQL
SQLite
MongoDB
```

---

## 18. Potential Real-World Applications

The same application concept can be used for many real-world problems.

### Traffic Monitoring

Detect and count:

```text
Cars
Motorcycles
Buses
Trucks
Pedestrians
```

### Agriculture

Detect:

```text
Fruits
Plants
Animals
Plant diseases
```

### Smart City

Detect:

```text
Vehicles
People
Garbage
Traffic conditions
```

### Retail

Detect:

```text
Products
Customers
Empty shelves
```

### Security

Detect:

```text
People
Vehicles
Restricted objects
```

### Waste Management

Detect and classify:

```text
Plastic
Paper
Glass
Metal
Organic waste
```

---

## 19. Troubleshooting

### Streamlit Command Not Found

If you receive:

```text
streamlit is not recognized
```

try:

```bash
python -m streamlit run app.py
```

### Module Not Found

If Python reports:

```text
ModuleNotFoundError
```

install the dependencies again:

```bash
pip install -r requirements.txt
```

### YOLO Model Cannot Load

Make sure the Ultralytics package is installed:

```bash
pip install ultralytics
```

### No Objects Detected

Try lowering the confidence threshold.

For example, change:

```text
0.50
```

to:

```text
0.25
```

### Application Is Slow

Use a lightweight YOLO model and smaller images.

Performance also depends on:

* CPU
* GPU
* Image resolution
* YOLO model size

---

## 20. Running with Python Virtual Environment

Creating a virtual environment is recommended.

Create one using:

```bash
python -m venv venv
```

### Windows

Activate it using:

```bash
venv\Scripts\activate
```

### Linux / macOS

Activate it using:

```bash
source venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Then run:

```bash
streamlit run app.py
```

---

## 21. Learning Objectives

By completing this project, learners can understand:

1. How to create a simple Python web application with Streamlit.
2. How to upload and process images.
3. How YOLO performs object detection.
4. How to extract YOLO detection results.
5. How to count detected objects.
6. How to calculate object-class distributions.
7. How to use Pandas for simple data analysis.
8. How to visualize results using Streamlit.
9. How AI models can be integrated into practical applications.

---

## 22. Basic Concept

The project combines three important components:

```text
Python
   +
Streamlit
   +
YOLO
```

Python handles the program logic.

Streamlit provides the user interface.

YOLO provides Artificial Intelligence for object detection.

Together, they create an intelligent web application that can analyze images automatically.

---

## 23. License

This project is intended for:

* Educational purposes
* Workshops
* Research demonstrations
* AI learning
* Computer vision experiments

Please check the licenses and terms of any external models or libraries before using the project commercially.

---

## 24. Conclusion

This project demonstrates how a powerful Artificial Intelligence model can be integrated into a simple Python application.

With only a few Python libraries, users can upload an image and automatically obtain information about:

```text
What objects are detected?
How many objects are detected?
How many different types are detected?
Which object appears most frequently?
What percentage does each object represent?
```

This provides a simple introduction to developing an **Intelligent Application Using Python with AI**.
