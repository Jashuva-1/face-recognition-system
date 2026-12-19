// Student registration logic for register.html
// (The face scanner now lives in scan.js and runs on its own, with no button.)
document.addEventListener("DOMContentLoaded", function () {
    const registrationForm = document.getElementById("registration-form");
    if (!registrationForm) return;

    const messageBox = document.getElementById("message");

    registrationForm.addEventListener("submit", function (event) {
        event.preventDefault();

        const formData = new FormData(registrationForm);
        messageBox.style.color = "";
        messageBox.textContent = "Registering…";

        // Relative URL: works whether you open the site as localhost or 127.0.0.1
        fetch("/register", {
            method: "POST",
            body: formData
        })
        .then(response => response.json().then(data => ({ ok: response.ok, data })))
        .then(({ ok, data }) => {
            messageBox.style.color = ok ? "" : "#b42318";
            messageBox.textContent = data.message;   // textContent: never treated as HTML
            if (ok) registrationForm.reset();
        })
        .catch(error => {
            console.error("Error registering student:", error);
            messageBox.style.color = "#b42318";
            messageBox.textContent = "Error registering student.";
        });
    });
});
