/**
 * EmoVision AI - Client-side Webcam Controller
 * Uses standard HTML5 MediaDevices API and offscreen Canvas.
 */

let webcamStream = null;

function initWebcam() {
    const videoElem = document.getElementById("webcam-video");
    const statusElem = document.getElementById("webcam-status-msg");
    if (!videoElem) return;

    if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
        if (statusElem) statusElem.innerText = "Requesting camera access...";
        navigator.mediaDevices.getUserMedia({
            video: {
                width: { ideal: 640 },
                height: { ideal: 480 },
                facingMode: "user"
            },
            audio: false
        })
        .then(function(stream) {
            webcamStream = stream;
            videoElem.srcObject = stream;
            videoElem.play();
            if (statusElem) {
                statusElem.innerText = "Camera active. Click 'Take Snapshot' to capture.";
                statusElem.className = "text-success small";
            }
        })
        .catch(function(err) {
            console.error("Webcam access error:", err);
            if (statusElem) {
                statusElem.innerText = "Camera access denied or unavailable: " + err.message;
                statusElem.className = "text-danger small";
            }
        });
    } else {
        if (statusElem) {
            statusElem.innerText = "getUserMedia not supported in this browser.";
            statusElem.className = "text-danger small";
        }
    }
}

function stopWebcam() {
    if (webcamStream) {
        webcamStream.getTracks().forEach(track => track.stop());
        webcamStream = null;
    }
    const videoElem = document.getElementById("webcam-video");
    if (videoElem) {
        videoElem.srcObject = null;
    }
}

function captureSnapshot() {
    const videoElem = document.getElementById("webcam-video");
    const outputInput = document.getElementById("webcam-store-input");
    if (!videoElem || !videoElem.videoWidth) return;

    const canvas = document.createElement("canvas");
    canvas.width = videoElem.videoWidth;
    canvas.height = videoElem.videoHeight;
    const ctx = canvas.getContext("2d");

    // Mirror image to match preview
    ctx.translate(canvas.width, 0);
    ctx.scale(-1, 1);
    ctx.drawImage(videoElem, 0, 0, canvas.width, canvas.height);

    const dataUrl = canvas.toDataURL("image/jpeg", 0.92);

    // Stop camera
    stopWebcam();

    // Send data to Dash hidden input
    if (outputInput) {
        // Set value and trigger native event so Dash callback receives it
        const nativeInputValueSetter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, "value").set;
        nativeInputValueSetter.call(outputInput, dataUrl);
        outputInput.dispatchEvent(new Event("input", { bubbles: true }));
    }
}

// Global click event delegation for camera controls
document.addEventListener("click", function(e) {
    if (e.target && (e.target.id === "btn-open-camera" || e.target.closest("#btn-open-camera"))) {
        setTimeout(initWebcam, 250);
    } else if (e.target && (e.target.id === "btn-snap-camera" || e.target.closest("#btn-snap-camera"))) {
        captureSnapshot();
    } else if (e.target && (e.target.id === "btn-close-camera" || e.target.closest("#btn-close-camera") || e.target.id === "modal-close-x")) {
        stopWebcam();
    }
});
