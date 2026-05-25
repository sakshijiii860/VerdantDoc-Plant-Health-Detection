import os
import numpy as np
import streamlit as st
import tensorflow as tf
import matplotlib.pyplot as plt

from PIL import Image
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import GlobalAveragePooling2D
from tensorflow.keras.models import Model,load_model
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.callbacks import ReduceLROnPlateau

st.set_page_config(
page_title="VerdantDoc",
page_icon="🌿",
layout="wide"
)

MODEL="saved_model.keras"
DATASET="dataset"
SIZE=224

st.markdown("""
# 🌿 VerdantDoc
### AI Plant Disease Detection System

Upload plant leaf image → detect disease
""")

#################################################
# TRAIN
#################################################

def train():

    train_gen=ImageDataGenerator(

        rescale=1/255,

        validation_split=.2,

        rotation_range=20,

        zoom_range=.2,

        horizontal_flip=True

    )

    train=train_gen.flow_from_directory(

        DATASET,

        target_size=(SIZE,SIZE),

        subset="training",

        batch_size=32

    )


    val=train_gen.flow_from_directory(

        DATASET,

        target_size=(SIZE,SIZE),

        subset="validation",

        batch_size=32

    )



    base=MobileNetV2(

        include_top=False,

        weights="imagenet",

        input_shape=(224,224,3)

    )

    base.trainable=False



    x=base.output

    x=GlobalAveragePooling2D()(x)

    x=Dense(

        128,

        activation="relu"

    )(x)


    predictions=Dense(

        train.num_classes,

        activation="softmax"

    )(x)


    model=Model(

        base.input,

        predictions

    )


    model.compile(

        optimizer="adam",

        loss="categorical_crossentropy",

        metrics=["accuracy"]

    )


    stop=EarlyStopping(

        patience=3,

        restore_best_weights=True

    )


    reduce=ReduceLROnPlateau(

        patience=2

    )


    history=model.fit(

        train,

        validation_data=val,

        epochs=15,

        callbacks=[stop,reduce]

    )



    model.save(MODEL)


    return model,history,train.class_indices


#################################################

if os.path.exists(MODEL):

    model=load_model(MODEL)

    classes=list(

        os.listdir(DATASET)

    )

else:

    st.warning(

        "Training model..."

    )

    model,history,class_map=train()

    classes=list(class_map.keys())

    st.success(

        "Training complete"

    )


#################################################

upload=st.file_uploader(

"Upload Leaf",

type=["jpg","png","jpeg"]

)

if upload:


    image=Image.open(upload)

    col1,col2=st.columns(2)


    with col1:

        st.image(

            image,

            use_container_width=True

        )


    img=image.resize(

        (SIZE,SIZE)

    )


    img=np.array(img)/255


    img=np.expand_dims(

        img,

        axis=0

    )


    pred=model.predict(

        img

    )[0]


    idx=np.argmax(

        pred

    )


    disease=classes[idx]

    conf=np.max(

        pred

    )*100


    with col2:

        st.success(

            f"Disease: {disease}"

        )

        st.metric(

            "Confidence",

            f"{conf:.2f}%"

        )


        st.progress(

            int(conf)

        )


#################################################
# SHOW TOP 5 PREDICTIONS
#################################################

    st.subheader(

        "Top Predictions"
    )

    for i,p in enumerate(

        pred

    ):

        st.write(

            classes[i],

            round(

                p*100,

                2

            ),

            "%"
        )



#################################################
# REPORT
#################################################

    report=f"""
Prediction={disease}

Confidence={conf}
"""


    st.download_button(

        "Download Report",

        report,

        file_name="prediction.txt"

    )