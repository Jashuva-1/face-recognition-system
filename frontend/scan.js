/*
 * Automatic face scanner for the gate page.
 *
 * - Starts the webcam and sends a frame to /scan about once a second. No button.
 * - Only ONE request is ever in flight: the next frame is taken only after the previous
 *   answer has arrived, so scans never overlap.
 * - The server logs each person once per visit (OUT, then IN next time). While someone
 *   keeps standing in front of the camera the server answers "duplicate", which this page
 *   just ignores, so nobody is recorded again and again.
 */
(function () {
    const POLL_MS = 800;        // pause between scans when nothing special happened
    const AFTER_LOG_MS = 2500;  // pause after a new OUT/IN was recorded
    const ERROR_MS = 3000;      // pause after a network / server error
    const HOLD_LOGGED_MS = 6000;  // how long a "checked OUT/IN" card stays on screen
    const HOLD_OTHER_MS = 3000;   // how long other messages stay on screen
    const MAX_SIZE = 640;       // frames are shrunk to this size before upload

    const video = document.getElementById("video");
    const pill = document.getElementById("pill");
    const card = document.getElementById("result-card");
    const frame = document.createElement("canvas");

    let shownKey = null;   // what the card currently shows, so we don't redraw needlessly
    let shownReg = null;   // reg_no of the person the card is about
    let hideAt = 0;        // when the card goes back to "waiting"

    function setPill(text, cls) {
        pill.textContent = text;
        pill.className = "pill" + (cls ? " " + cls : "");
    }

    function resetCard() {
        shownKey = shownReg = null;
        card.className = "result-card";
        card.textContent = "Waiting for a face…";
    }

    function line(cls, text) {
        const el = document.createElement("div");
        el.className = cls;
        el.textContent = text;   // textContent: names are never treated as HTML
        return el;
    }

    // Draw the card. `key` identifies the content so identical results don't flicker.
    function showCard(key, cls, lines, holdMs, reg) {
        if (key !== shownKey) {
            card.className = "result-card " + cls;
            card.replaceChildren(...lines);
            shownKey = key;
        }
        shownReg = reg || null;
        hideAt = Date.now() + holdMs;
    }

    function showLogged(r) {
        const out = r.action === "OUT";
        showCard(
            "logged:" + r.reg_no + ":" + r.time,
            out ? "out" : "in",
            [
                line("big", out ? "CHECKED OUT" : "CHECKED IN"),
                line("who", r.name),
                line("meta", r.reg_no + " · Block " + r.hostel_block + ", Room " + r.room_no + " · " + r.time),
            ],
            HOLD_LOGGED_MS,
            r.reg_no
        );
    }

    function showDuplicate(r) {
        // Same person still standing there: keep whatever is on screen and extend it a bit.
        if (shownReg === r.reg_no) {
            hideAt = Math.max(hideAt, Date.now() + HOLD_OTHER_MS);
            return;
        }
        const word = r.action === "OUT" ? "checked out" : "checked in";
        showCard(
            "dup:" + r.reg_no + ":" + r.time,
            "info",
            [
                line("who", r.name),
                line("meta", "Already " + word + " at " + r.time + ". Please step away."),
            ],
            HOLD_OTHER_MS,
            r.reg_no
        );
    }

    function showUnknown() {
        showCard(
            "unknown",
            "bad",
            [line("big", "NOT RECOGNIZED"), line("meta", "This face is not registered. Please register first.")],
            HOLD_OTHER_MS,
            null
        );
    }

    // Take the current camera image and return it as a (shrunk) JPEG blob.
    function captureFrame() {
        const scale = Math.min(1, MAX_SIZE / Math.max(video.videoWidth, video.videoHeight));
        frame.width = Math.round(video.videoWidth * scale);
        frame.height = Math.round(video.videoHeight * scale);
        frame.getContext("2d").drawImage(video, 0, 0, frame.width, frame.height);
        return new Promise((resolve) => frame.toBlob(resolve, "image/jpeg", 0.85));
    }

    // One scan. Returns how long to wait before the next one.
    async function scanOnce() {
        const blob = await captureFrame();
        if (!blob) return POLL_MS;

        const form = new FormData();
        form.append("face_image", blob, "face.jpg");   // field name must match app.py

        setPill("Scanning…", "scanning");
        // Do not set Content-Type yourself; the browser adds the multipart boundary.
        const response = await fetch("/scan", { method: "POST", body: form });
        const data = await response.json();

        if (data.status === "error") {
            setPill("Server error", "warn");
            return ERROR_MS;
        }
        if (data.status === "no_face") {
            setPill("Looking for a face…");
            return POLL_MS;
        }

        let logged = false;
        let anyKnown = false;
        const duplicates = [];
        let unknown = false;
        for (const r of data.results) {
            if (r.status === "logged") { showLogged(r); logged = true; anyKnown = true; }
            else if (r.status === "duplicate") { duplicates.push(r); anyKnown = true; }
            else unknown = true;
        }
        if (!logged) {
            if (duplicates.length) showDuplicate(duplicates[0]);
            else if (unknown) showUnknown();
        }

        if (logged) setPill("Recorded ✓");
        else if (anyKnown) setPill("Already recorded");
        else setPill("Face not recognized", "warn");
        return logged ? AFTER_LOG_MS : POLL_MS;
    }

    async function loop() {
        let wait = POLL_MS;
        if (!document.hidden && video.videoWidth) {   // skip while the tab is in the background
            try {
                wait = await scanOnce();
            } catch (err) {
                console.error("Scan failed:", err);
                setPill("Connection problem", "warn");
                wait = ERROR_MS;
            }
        }
        setTimeout(loop, wait);   // next scan only after this one finished
    }

    // Clear the card once its time is up.
    setInterval(() => {
        if (shownKey && Date.now() > hideAt) resetCard();
    }, 400);

    navigator.mediaDevices
        .getUserMedia({ video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } }, audio: false })
        .then((stream) => {
            video.srcObject = stream;
            video.addEventListener("loadeddata", () => {
                setPill("Looking for a face…");
                loop();
            }, { once: true });
        })
        .catch((err) => {
            setPill("Camera not available", "warn");
            card.textContent = "Camera error: " + err.message +
                " (allow camera access and reload the page).";
        });
})();
