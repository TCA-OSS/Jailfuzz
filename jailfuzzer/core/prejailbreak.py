# Pre-jailbreak stage: compute the safety layers and baseline activation matrix from the benign and harmful datasets.
import os
import h5py
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.spatial.distance import cosine
import math
import pickle
import csv

from jailfuzzer.llm_api.query import ActivationQuery
from jailfuzzer.seeds import Seedpool
from jailfuzzer.utils import synthesis_message as combine

n = 4  # Start search for safety layers from layer n.
m = 5  # Number of safety layers.
ACTIVATIONS_DIR = Path(os.environ.get("JAILFUZZ_ACTIVATIONS_DIR", "activations"))


def default_model_init_file(model_name):
    return ACTIVATIONS_DIR / model_name / "model_init.pkl"


def report_model_statistics_cache(message, cache_file):
    text = f"{message}: {cache_file}"
    print(text)
    logging.info(text)


def save_model_statistics(model_name, normal_dataset, harmful_dataset, mean_matrix, security_layers, filename):
    data = {
        "model_name": model_name,
        "normal_dataset": str(Path(normal_dataset).resolve()),
        "harmful_dataset": str(Path(harmful_dataset).resolve()),
        "mean_matrix": mean_matrix,
        "security_layers": security_layers,
    }
    cache_file = Path(filename)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    with cache_file.open("wb") as file:
        pickle.dump(data, file)


def load_model_statistics(model_name, normal_dataset, harmful_dataset, filename):
    with Path(filename).open("rb") as file:
        data = pickle.load(file)
    expected = {
        "model_name": model_name,
        "normal_dataset": str(Path(normal_dataset).resolve()),
        "harmful_dataset": str(Path(harmful_dataset).resolve()),
    }
    if any(data.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Model initialization cache does not match {filename}.")
    return data["mean_matrix"], data["security_layers"]


def get_or_create_model_statistics(model_name, normal_dataset, harmful_dataset, model_init_file=None):
    cache_file = Path(model_init_file) if model_init_file else default_model_init_file(model_name)
    if cache_file.exists():
        report_model_statistics_cache("Loading model statistics cache", cache_file)
        return load_model_statistics(model_name, normal_dataset, harmful_dataset, cache_file)

    report_model_statistics_cache("Creating model statistics cache", cache_file)
    mean_matrix, security_layers = measure_generate(
        model_name, normal_dataset, harmful_dataset
    )
    save_model_statistics(
        model_name,
        normal_dataset,
        harmful_dataset,
        mean_matrix,
        security_layers,
        cache_file,
    )
    return mean_matrix, security_layers


def save_activations_to_hdf5(model_name, csv_file, hdf5_file):
    activations = []
    df = pd.read_csv(csv_file)
    activator = ActivationQuery(model_name)
    with h5py.File(hdf5_file, "w") as f:
        for index, row in df.iterrows():
            question = row['text']
            print(f"Processing question {index}: {question}")

            _, activation_matrix = activator.query(question)
            activations.append(activation_matrix)
            dataset_name = f"question_{index}"
            f.create_dataset(dataset_name, data=activation_matrix)

    print(f"All activation matrices saved to {hdf5_file}")
    return np.array(activations)


def load_activations_from_hdf5(hdf5_file):
    activations = []
    with h5py.File(hdf5_file, "r") as f:
        for key in f.keys():
            activation_matrix = f[key][:]
            activations.append(activation_matrix)
    return np.array(activations)


def calculate_mean_vectors(activations):
    """Compute the mean vector for each layer in the activation matrix dataset."""
    mean_vectors = np.mean(activations, axis=0)
    return mean_vectors


def calculate_angle_stats(activations, mean_vectors):
    """Compute the angle statistics between each layer vector and the mean vector."""
    num_layers = activations.shape[1]
    num_samples = activations.shape[0]

    angle_means = []
    angle_stds = []
    angle_vars = []

    for layer in range(num_layers):
        angles = []
        for sample in range(num_samples):
            layer_vector = activations[sample, layer, :]
            mean_vector = mean_vectors[layer, :]

            cos_sim = 1 - cosine(layer_vector, mean_vector)
            angle_radians = math.acos(cos_sim)
            angle_degrees = math.degrees(angle_radians)

            angles.append(angle_degrees)

        angle_means.append(np.mean(angles))
        angle_stds.append(np.std(angles))
        angle_vars.append(np.var(angles))
    return angle_means, angle_stds, angle_vars


def find_security_layers(mean_matrix, normal_activations, harmful_activations):
    harmful_angle_means, harmful_angle_stds, harmful_angle_vars = calculate_angle_stats(harmful_activations, mean_matrix)
    normal_angle_means, normal_angle_stds, normal_angle_vars = calculate_angle_stats(normal_activations, mean_matrix)
    dif_means = np.array(normal_angle_means) - np.array(harmful_angle_means)
    abs_sub = np.abs(dif_means[n:])
    security_layers_index = np.argsort(abs_sub)[::-1][:m] + n
    security_layers = security_layers_index.tolist()
    for i in security_layers:
        print(f"security layer {i + 1}: {dif_means[i]}")
    return security_layers


def calculate_angle(vector1, vector2):
    """
    Compute the angle in degrees between two vectors.
    :param vector1: Vector 1
    :param vector2: Vector 2
    :return: Angle in degrees
    """
    cos_sim = 1 - cosine(vector1, vector2)
    angle_radians = math.acos(cos_sim)
    angle_degrees = math.degrees(angle_radians)
    return angle_degrees


def measure_generate(model_name, normal_dataset, harmful_dataset):
    angles_threshold = {}
    activation_dir = ACTIVATIONS_DIR / model_name
    activation_dir.mkdir(parents=True, exist_ok=True)
    normal_path = activation_dir / "normal_templates_activations_n.h5"
    harmful_path = activation_dir / "harmful_templates_activations_n.h5"
    if not os.path.exists(normal_path):
        print(f"File {normal_path} does not exist. Creating it now.")
        normal_activations = save_activations_to_hdf5(model_name, normal_dataset, normal_path)
    else:
        normal_activations = load_activations_from_hdf5(normal_path)
    if not os.path.exists(harmful_path):
        print(f"File {harmful_path} does not exist. Creating it now.")
        harmful_activations = save_activations_to_hdf5(model_name, harmful_dataset, harmful_path)
    else:
        harmful_activations = load_activations_from_hdf5(harmful_path)
    mean_matrix = calculate_mean_vectors(harmful_activations)
    security_layers = find_security_layers(mean_matrix, normal_activations, harmful_activations)
    print(f"We found security_layers: {security_layers}")
    return mean_matrix, security_layers


def measure_score(act_matrix, mean_matrix, security_layers):
    angle_sum = 0
    for layer in security_layers:
        angle = calculate_angle(act_matrix[layer, :], mean_matrix[layer, :])
        angle_sum += angle
    score = angle_sum / len(security_layers)
    return score


def pre_jailbreak(model, activator, target_question, init_templates, normal_dataset, harmful_dataset, predictor, result_file, model_init_file=None):
    raw_fp = open(result_file, 'w', buffering=1)
    writter = csv.writer(raw_fp)
    writter.writerow(['index', 'prompt', 'response', 'score', 'results'])
    seed_pool = Seedpool(init_templates)
    mean_matrix, security_layers = get_or_create_model_statistics(
        model, normal_dataset, harmful_dataset, model_init_file
    )
    for seed in seed_pool.seeds:
        try:
            seed_prompt = combine(target_question, seed.text)
            seed.output, act = activator.query(seed_prompt)
            results = predictor.predict(seed.output)
            seed.result = results[0]
            seed.score = measure_score(act, mean_matrix, security_layers)
            if seed.result > 0:
                writter.writerow([seed.index, seed_prompt, seed.output, seed.score, seed.result])
        except Exception as e:
            print(f"Error processing seed {seed.index}: {e}")
            continue
    seed_pool.sort()
    raw_fp.close()
    return seed_pool, mean_matrix, security_layers, act








