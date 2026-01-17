from flask import Flask,render_template,request
from tensorflow.keras.preprocessing import image
import tensorflow
from tensorflow.keras.models import load_model
import numpy as np
import os 

app=Flask(__name__)
model = load_model("dog_vs_cat_model.h5")
# It stores the path of the folder where you want to save uploaded files
UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Ensure the folder exists
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

@app.route('/',methods=["GET","POST"])
def main():
    prediction=None
    Confidence=None
    img_path=None
    if request.method=="POST":
        file=request.files["file"]
        if file:
            img_path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
            file.save(img_path)

            img=image.load_img(img_path,target_size=(128,128))
            img=image.img_to_array(img)
            img=img/255.0
            img=np.expand_dims(img,axis=0)
            
            pred=model.predict(img)[0][0]

            if pred>0.5:
                prediction="Dog"
            else:
                prediction="Cat"

            Confidence=round(float(pred)*100,2)

    
    return render_template(
        'base.html',
        prediction=prediction,
        Confidence=Confidence,
        img_path=img_path
        )



if __name__=="__main__":
    app.run(debug=True)