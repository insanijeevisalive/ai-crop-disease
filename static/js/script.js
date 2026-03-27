const input = document.getElementById("imageInput");
const preview = document.getElementById("preview");
const loader = document.getElementById("loader");
const resultDiv = document.getElementById("result");

// Image Preview
input.addEventListener("change", () => {
    const file = input.files[0];

    if (file) {
        preview.src = URL.createObjectURL(file);
        preview.style.display = "block";
    }
});

// Upload + Prediction
async function uploadImage() {
    if (input.files.length === 0) {
        resultDiv.innerHTML = "Please select an image!";
        return;
    }

    const formData = new FormData();
    formData.append("file", input.files[0]);

    loader.classList.remove("hidden");
    resultDiv.innerHTML = "";

    const response = await fetch("/predict", {
        method: "POST",
        body: formData
    });

    const data = await response.json();

    loader.classList.add("hidden");

    resultDiv.innerHTML = `
        <p><b>Disease:</b> ${data.disease}</p>
        <p><b>Confidence:</b> ${data.confidence}</p>
        <p><b>Treatment:</b> ${data.treatment}</p>
    `;
}