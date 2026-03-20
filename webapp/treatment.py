treatments = {
    "Apple___Apple_scab": "Use fungicide spray and remove infected leaves.",
    "Apple___Black_rot": "Prune affected areas and apply fungicide.",
    "Tomato___Late_blight": "Avoid water on leaves and use copper spray."
}

def get_treatment(disease):
    return treatments.get(disease, "No treatment available.")