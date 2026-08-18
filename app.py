import streamlit as st
from PIL import Image
from ultralytics import YOLO
import pandas as pd
import numpy as np


# =========================================================
# STREAMLIT PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="YOLO Object Detection",
    page_icon="🔍",
    layout="wide"
)


# =========================================================
# TITLE
# =========================================================
st.title("🔍 YOLO Object Detection & Counter")

st.write(
    """
    Upload an image and this application will use YOLO Artificial Intelligence
    to detect objects, count the total number of objects, and calculate
    how many different types of objects are detected.
    """
)


# =========================================================
# LOAD YOLO MODEL
# =========================================================
@st.cache_resource
def load_model():
    model = YOLO("yolo26n.pt")
    return model


try:
    model = load_model()

except Exception as error:
    st.error("Failed to load YOLO model.")
    st.exception(error)
    st.stop()


# =========================================================
# SIDEBAR
# =========================================================
st.sidebar.title("⚙️ Detection Settings")

confidence_threshold = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.10,
    max_value=1.00,
    value=0.35,
    step=0.05
)

st.sidebar.info(
    """
    Lower confidence:
    detects more objects.

    Higher confidence:
    detects only objects with stronger confidence.
    """
)


# =========================================================
# FILE UPLOADER
# =========================================================
uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png", "webp"]
)


# =========================================================
# PROCESS IMAGE
# =========================================================
if uploaded_file is not None:

    try:

        # Read image
        image = Image.open(uploaded_file).convert("RGB")

        # =================================================
        # ORIGINAL IMAGE
        # =================================================
        col1, col2 = st.columns(2)

        with col1:

            st.subheader("📷 Original Image")

            st.image(
                image,
                use_container_width=True
            )


        # =================================================
        # YOLO DETECTION
        # =================================================
        with st.spinner("AI is detecting objects..."):

            image_array = np.array(image)

            results = model.predict(
                source=image_array,
                conf=confidence_threshold,
                verbose=False
            )


        # Get first prediction result
        result = results[0]


        # =================================================
        # ANNOTATED IMAGE
        # =================================================
        annotated_image = result.plot()

        # Convert BGR to RGB
        annotated_image = annotated_image[:, :, ::-1]


        with col2:

            st.subheader("🤖 Detection Result")

            st.image(
                annotated_image,
                use_container_width=True
            )


        # =================================================
        # GET DETECTED BOXES
        # =================================================
        boxes = result.boxes


        if boxes is None or len(boxes) == 0:

            st.warning(
                "No objects were detected. "
                "Try lowering the confidence threshold."
            )

            st.stop()


        # =================================================
        # GET CLASS IDs
        # =================================================
        class_ids = (
            boxes.cls
            .cpu()
            .numpy()
            .astype(int)
        )


        # =================================================
        # GET CONFIDENCE VALUES
        # =================================================
        confidence_scores = (
            boxes.conf
            .cpu()
            .numpy()
        )


        # =================================================
        # GET YOLO CLASS NAMES
        # =================================================
        class_names = result.names


        # =================================================
        # CONVERT CLASS IDs TO NAMES
        # =================================================
        detected_objects = []

        for class_id in class_ids:

            object_name = class_names[class_id]

            detected_objects.append(
                object_name
            )


        # =================================================
        # CREATE DATAFRAME
        # =================================================
        detection_df = pd.DataFrame(
            {
                "Object": detected_objects,
                "Confidence": confidence_scores
            }
        )


        detection_df["Confidence"] = (
            detection_df["Confidence"]
            .round(3)
        )


        # =================================================
        # TOTAL NUMBER OF OBJECTS
        # =================================================
        total_objects = len(
            detection_df
        )


        # =================================================
        # NUMBER OF DIFFERENT OBJECT TYPES
        # =================================================
        different_types = (
            detection_df["Object"]
            .nunique()
        )


        # =================================================
        # COUNT EACH OBJECT TYPE
        # =================================================
        object_counts = (
            detection_df["Object"]
            .value_counts()
            .reset_index()
        )


        object_counts.columns = [
            "Object",
            "Count"
        ]


        # =================================================
        # CALCULATE PERCENTAGE
        # =================================================
        object_counts["Percentage"] = (
            (
                object_counts["Count"]
                / total_objects
            )
            * 100
        ).round(2)


        # =================================================
        # MOST COMMON OBJECT
        # =================================================
        most_common_object = (
            object_counts.iloc[0]["Object"]
        )


        most_common_count = int(
            object_counts.iloc[0]["Count"]
        )


        # =================================================
        # DASHBOARD
        # =================================================
        st.divider()

        st.header("📊 Object Detection Summary")


        metric1, metric2, metric3, metric4 = st.columns(4)


        metric1.metric(
            label="Total Objects",
            value=total_objects
        )


        metric2.metric(
            label="Different Object Types",
            value=different_types
        )


        metric3.metric(
            label="Most Common Object",
            value=most_common_object
        )


        metric4.metric(
            label="Most Common Count",
            value=most_common_count
        )


        # =================================================
        # OBJECT COUNT TABLE
        # =================================================
        st.subheader(
            "📋 Detected Objects by Type"
        )


        st.dataframe(
            object_counts,
            use_container_width=True,
            hide_index=True
        )


        # =================================================
        # BAR CHART
        # =================================================
        st.subheader(
            "📈 Object Distribution"
        )


        chart_data = (
            object_counts
            .set_index("Object")[["Count"]]
        )


        st.bar_chart(
            chart_data
        )


        # =================================================
        # INDIVIDUAL DETECTIONS
        # =================================================
        st.subheader(
            "🔎 Individual Detection Results"
        )


        st.dataframe(
            detection_df,
            use_container_width=True,
            hide_index=True
        )


        # =================================================
        # CALCULATION
        # =================================================
        st.subheader(
            "🧮 Object Calculation"
        )


        st.write(
            f"### Total detected objects: {total_objects}"
        )


        st.write(
            f"### Different object types: {different_types}"
        )


        st.write(
            f"### Most common object: {most_common_object}"
        )


        st.write("---")


        # =================================================
        # SHOW EACH OBJECT CALCULATION
        # =================================================
        for _, row in object_counts.iterrows():

            object_name = row["Object"]

            count = int(
                row["Count"]
            )

            percentage = row["Percentage"]


            st.write(
                f"""
                **{object_name}**

                Number detected: **{count}**

                Percentage:
                **{count} / {total_objects} × 100 = {percentage}%**
                """
            )


    except Exception as error:

        st.error(
            "An error occurred while processing the image."
        )

        st.exception(
            error
        )


# =========================================================
# BEFORE IMAGE IS UPLOADED
# =========================================================
else:

    st.info(
        "👆 Upload an image to start object detection."
    )
