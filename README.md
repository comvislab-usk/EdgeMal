<div align="center">

[![Paper](https://img.shields.io/badge/paper-IEEE%20ICONS--IoT%202025-blue.svg)](https://ieeexplore.ieee.org/document/11211206)

# Implementation of Edge AI for Malaria Detection With Visualization on Streamlit Application

Muthmainnah Muthmainnah (Universitas Syiah Kuala), [Kahlil Muchtar (Universitas Syiah Kuala, COMVISLAB USK)](https://comvis.mystrikingly.com/), Maulisa Oktiana (Universitas Syiah Kuala), Afnan Afnan (Universitas Syiah Kuala), Fardian Fardian(Universitas Syiah Kula), and Hendra Kurniawan (Universitas Syiah Kuala)<br>

</div>

---

<div align="justify">

> **Abstract:** _Malaria remains a significant global health concern, particularly in tropical regions. Although microscopic examination is commonly used for malaria detection, lacking skilled personnel increases the risk of diagnostic errors. Therefore, technology-based solutions are needed to improve diagnostic accuracy and efficiency. This study develops a malaria detection system from microscopic blood cell images using Convolutional Neural Network (CNN) algorithms with EfficientNet-B0, ResNet-34, and MobileNetV2 architectures. The dataset utilized in this study was obtained from Kaggle. The trained models were then integrated into an edge AI device, namely Nvidia Jetson Orin Nano, and visualized using Streamlit. Evaluation results indicated that the ResNet-34 architecture achieved the best performance, with an accuracy of 93%, recall of 92%, precision of 94%, specificity of 94%, and an F1-score of 93%. This system enables fast, accurate, realtime malaria detection on edge computing devices._

</div><br>

<p align="center">
  <img style="width: 70%" src="Media/Fig 1.jpg">
</p>

<small>_Fig. 1. The overall system pipeline, including Edge Layer, AI Enable Layer, Applicaion Layer, and Web End User Layer._</small>

---

## 📊 Data 

Please download the dataset used in this study from the Google Drive links below. The dataset is provided in both Normal and Infected versions, along with predefined training, validation, and testing splits.

  [🔗 Google Drive Link](https://drive.google.com/drive/folders/1Tb2y4p0DSTFMZp6NsmXPiGSD3ikTwkZT)


---

## ⚙️ Hyperparameters

<p align="center"><b>Table 1. Hyperparameter Settings For Model Training</b></p>
<div align="center">
  <small>
    <table >
        <tr style="background-color:#b3b3b3; text-align:center;">
            <th>Parameter</th>
            <th>EffNet-B0</th>
            <th>ResNet-34</th>
            <th>MobNetV2 </th>
        </tr>
        <tr>
            <td>
            Epoch
            </td>
            <td>50</td>
            <td>50</td>
            <td>50</td>
        </tr>
        <tr>
            <td>Batch Size</td>
            <td>2</td>
            <td>2</td>
            <td>2</td>
        </tr>
        <tr>
            <td>Loss Function </td>
            <td>Cross Entropy</td>
            <td>Cross Entropy</td>
            <td>Cross Entropy</td>
        </tr>
        <tr>
            <td>Optimizer</td>
            <td>SGD</td>
            <td>SGD</td>
            <td>SGD</td>
        </tr>
        <tr>
            <td >Learning Rate</td>
            <td>0.01</td>
            <td>0.01</td>
            <td>0.01</td>
        </tr>
        </tr>
    </table>
  </small>
</div>

---

### 🚀 Run Streamlit Application

The Streamlit application has been provided in this repository. Follow the steps below to run the real-time defect detection interface.

- **Install Dependencies**

```python
pip pip install streamlit onnxruntime numpy opencv-python pillow
```

- **Run Streamlit App**

```python
stramlit run app3.py
```

<div style="margin-left: 20px;">
Make sure the trained model files is located in the correct directory.
</div>

---

## 📈 Results

<p align="center"><b>Table 1. Evaluation Metric Results</b></p>
<div align="center">
  <small>
    <table >
        <tr style="background-color:#b3b3b3; text-align:center;">
            <th>Metric</th>
            <th>EffNet-B0</th>
            <th>ResNet-34</th>
            <th>MobNetV2 </th>
        </tr>
        <tr style="text-align:center;" >
            <td>Training Time</td>
            <td>140m 46s</td>
            <td>92m 10s</td>
            <td>103m 6s</td>
        </tr>
        <tr style="text-align:center;" >
            <td>
            Accuracy
            </td>
            <td>90%</td>
            <td>93%</td>
            <td>90%</td>
        </tr>
        <tr style="text-align:center;">
            <td>Precision</td>
            <td>89%</td>
            <td>94%</td>
            <td>89%</td>
        </tr>
        <tr style="text-align:center;">
            <td >Recall</td>
            <td>90%</td>
            <td>92%</td>
            <td>90%</td>
        </tr>
        <tr style="text-align:center;">
            <td >Specificity</td>
            <td>89%</td>
            <td>94%</td>
            <td>89%</td>
        </tr>
        <tr style="text-align:center;">
            <td>F1-Score</td>
            <td>90%</td>
            <td>93%</td>
            <td>90%</td>
        </tr>
    </table>
  </small>
</div>
<br>

<p align="center">
  <img style="width: 60%" src="Media/Fig Bar Chart Comparation.jpg">
</p>

<small>_Fig. 2. Bar chart comparison of Evaluation metrics(accuracy, precision, recall, specificity, F1-score)._</small>
<br>

---

## 🎨 Qualitative Results

<p align="center">
  <img style="width: 50%" src="Media/Edge Ai.jpg"><br>
  <small><em>(a)</em></small>
</p>
<table align="center">
  <tr>
    <td align="center">
      <img src="Media/Streamlit 1.jpg" width="90%"><br>
      <small><em>(b)</em></small>
    </td>
    <td align="center">
      <img src="Media/Streamlit 2.jpg" width="90%"><br>
      <small><em>(c)</em></small>
    </td>
  </tr>
</table>

<small>_Fig. 3.  Streamlit Interface Malaria Detection; (a) Implementation System, (b) Interface Normal Cell Detect, and (c) Interface Malaria Cell Detect._</small>

---

## 📝 Citation

Please consider citing our paper in your publications if the project helps your research.

```
@inproceedings{Muhtmainnah2025edgeai,
  title={Implementation of Edge AI for Malaria Detection With Visualization on Streamlit Application},
  author={Muthmainnah, Kahlil Muchtar, Maulisa Oktiana, Afnan, Fardian, Hendra Kurniawan},
  booktitle={2025 IEEE International Conference on Networking, Intelligent Systems, and IoT (ICONS-IoT)},
  year={2025},
  doi={10.1109/ICONS-IoT65216.2025.11211206}
}
```
