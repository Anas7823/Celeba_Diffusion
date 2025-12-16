# 🎨 Génération de Visages avec un Modèle de Diffusion (DDPM)

Ce projet implémente un **Denoising Diffusion Probabilistic Model (DDPM)** en partant de zéro avec **TensorFlow/Keras**. Le modèle est entraîné sur le dataset **CelebA** pour générer de nouveaux visages réalistes en haute résolution (64x64 RGB).

## 📋 Description

L'objectif est d'apprendre à un réseau de neurones à inverser un processus de diffusion. Le modèle prend en entrée une image de bruit pur (bruit gaussien) et la "débruite" progressivement sur plusieurs étapes temporelles pour révéler un visage cohérent.

### Caractéristiques principales :
* **Dataset :** CelebA (202 599 images de célébrités).
* **Résolution :** 64x64 pixels, 3 canaux (RGB).
* **Architecture :** U-Net modifié avec couches d'Attention (Multi-Head Attention).
* **Scheduler :** Cosine Beta Schedule (pour une diffusion plus efficace que le schedule linéaire classique).
* **Framework :** TensorFlow 2.x & Keras.

## 🛠️ Architecture du Modèle

Le cœur du projet repose sur un **U-Net** conditionné par le temps ($t$) :

1.  **Time Embedding :** Encodage sinusoïdal des pas de temps (similaire aux Transformers).
2.  **Downsampling (Encodeur) :** Blocs de convolution + GroupNormalization + MaxPooling.
3.  **Bottleneck :** Convolution + **Multi-Head Attention** pour capturer les dépendances globales.
4.  **Upsampling (Décodeur) :** Concaténation avec les connexions résiduelles (Skip connections) de l'encodeur.

## 🚀 Prérequis

Ce projet nécessite impérativement une **accélération GPU**.

**Environnement recommandé :**
* [Kaggle Notebooks](https://www.kaggle.com/) (GPU P100 gratuit - Recommandé).
* Google Colab (GPU T4).

### Bibliothèques
```python
tensorflow>=2.10
matplotlib
numpy
kagglehub (si exécution locale ou Colab)