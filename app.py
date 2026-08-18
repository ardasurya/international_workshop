import streamlit as st
from PIL import Image
from ultralytics import YOLO
import pandas as pd
import numpy as np

# =========================
# PAGE CONFIGURATION
# =========================
st.set_page_config(
    page_title="YOLO Object Detection & Counter",
    page_icon="🔎",
    layout="wide"
)

st.title("🔎 YOLO Object Detection & Counter")
st.write(
    "Upload an image. The application will detect objects using YOLO, "
    "count the total objects, and calculate how many different object types are detected."
)


# =========================
# LOAD YOLO MODEL
# =========================
@st.cache_resource
def load_model():
    model = YOLO("yolo26n.pt")
    return model


model = load_model()


# =========================
# SIDEBAR
# =========================
st.sidebar.header("Detection Settings")

confidence = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.10,
    max_value=1.00,
    value=0.35,
    step=0.05
)

st.sidebar.write(
    "Increase the confidence threshold if you want to reduce "
    "low-confidence detections."
)


# =========================
# IMAGE UPLOAD
# =========================
uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png", "webp"]
)


# =========================
# DETECTION PROCESS
# =========================
if uploaded_file is not None:

    # Read image
    image = Image.open(uploaded_file).convert("RGB")

    # Create two columns
    col1, col2 = st.columns(2)

    # Show original image
    with col1:
        st.subheader("Original Image")
        st.image(
            image,
            caption="Uploaded Image",
            use_container_width=True
        )

    # Run YOLO detection
    with st.spinner("Detecting objects..."):

        results = model.predict(
            source=np.array(image),
            conf=confidence,
            verbose=False
        )

    # Get first result
    result = results[0]

    # Generate image with bounding boxes
    annotated_image = result.plot()

    # YOLO result.plot() uses BGR
    # Streamlit expects RGB
    annotated_image = annotated_image[:, :, ::-1]

    # Show detection image
    with col2:
        st.subheader("Detection Result")

        st.image(
            annotated_image,
            caption="YOLO Detection Result",
            use_container_width=True
        )


    # =========================
    # GET DETECTION DATA
    # =========================
    boxes = result.boxes

    if boxes is not None and len(boxes) > 0:

        # Get class IDs
        class_ids = boxes.cls.cpu().numpy().astype(int)

        # Get confidence scores
        confidence_scores = boxes.conf.cpu().numpy()

        # Get class names
        class_names = result.names

        # Convert class IDs to object names
        detected_objects = []

        for class_id in class_ids:
            object_name = class_names[class_id]
            detected_objects.append(object_name)


        # =========================
        # CREATE DATAFRAME
        # =========================
        detection_df = pd.DataFrame({
            "Object": detected_objects,
            "Confidence": confidence_scores
        })

        detection_df["Confidence"] = detection_df[
            "Confidence"
        ].round(3)


        # =========================
        # COUNT OBJECTS
        # =========================

        # Total object detected
        total_objects = len(detection_df)

        # Number of different object types
        different_types = detection_df[
            "Object"
        ].nunique()


        # Count each object class
        object_counts = (
            detection_df["Object"]
            .value_counts()
            .reset_index()
        )

        object_counts.columns = [
            "Object",
            "Count"
        ]


        # Calculate percentage
        object_counts["Percentage"] = (
            object_counts["Count"]
            / total_objects
            * 100
        ).round(2)


        # Find most common object
        most_common_object = object_counts.iloc[0]["Object"]

        most_common_count = object_counts.iloc[0]["Count"]


        # =========================
        # DISPLAY SUMMARY
        # =========================
        st.divider()

        st.header("📊 Detection Summary")

        metric1, metric2, metric3, metric4 = st.columns(4)

        metric1.metric(
            "Total Objects",
            total_objects
        )

        metric2.metric(
            "Different Object Types",
            different_types
        )

        metric3.metric(
            "Most Common Object",
            most_common_object
        )

        metric4.metric(
            "Most Common Count",
            int(most_common_count)
        )


        # =========================
        # OBJECT COUNT TABLE
        # =========================
        st.subheader("Objects by Type")

        st.dataframe(
            object_counts,
            use_container_width=True,
            hide_index=True
        )


        # =========================
        # BAR CHART
        # =========================
        st.subheader("Object Distribution")

        chart_data = object_counts.set_index(
            "Object"
        )[["Count"]]

        st.bar_chart(chart_data)


        # =========================
        # INDIVIDUAL DETECTIONS
        # =========================
        st.subheader("Individual Detection Results")

        st.dataframe(
            detection_df,
            use_container_width=True,
            hide_index=True
        )


        # =========================
        # CALCULATION EXPLANATION
        # =========================
        st.subheader("🧮 Object Calculation")

        st.write(
            f"Total detected objects: **{total_objects}**"
        )

        st.write(
            f"Different object types: **{different_types}**"
        )

        st.write(
            f"Most common object: **{most_common_object}**"
        )


        # Display percentage for every object class
        for index, row in object_counts.iterrows():

            object_name = row["Object"]
            count = int(row["Count"])
            percentage = row["Percentage"]

            st.write(
                f"**{object_name}** : "
                f"{count} object(s) "
                f"({percentage}% of total objects)"
            )


    else:

        st.warning(
            "No objects detected. Try lowering the confidence threshold."
        )


else:

    st.info(
        "👆 Please upload an image to start object detection."
    )