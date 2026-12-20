const uploadButton = document.getElementById("upload-button");
const uploadFile = document.getElementById("upload-file");
function submitRecordingUpload(files) {
    if (!files.length || uploadButton.disabled) return;
    if (files.length !== 1) {
        const message = document.getElementById("drop-message");
        message.textContent = window.uiText("请一次上传一个录音文件。");
        message.hidden = false;
        return;
    }
    const transfer = new DataTransfer();
    transfer.items.add(files[0]);
    uploadFile.files = transfer.files;
    const form = document.createElement("form");
    form.method = "post";
    form.action = "/upload";
    form.enctype = "multipart/form-data";
    form.hidden = true;
    const csrf = document.createElement("input");
    csrf.name = "csrf";
    csrf.value = document.getElementById("upload-control").dataset.csrf;
    uploadFile.name = "audio";
    form.append(csrf, uploadFile);
    document.body.append(form);
    uploadButton.disabled = true;
    form.submit();
}
uploadButton.addEventListener("click", () => uploadFile.click());
uploadFile.addEventListener("change", () => submitRecordingUpload(uploadFile.files));
document.querySelectorAll("[data-upload-picker]").forEach(button => {
    button.addEventListener("click", () => uploadButton.click());
});
const dropPane = document.querySelector("[data-drop-upload]");
dropPane.addEventListener("dragover", event => {
    event.preventDefault();
    dropPane.classList.add("drag-over");
});
dropPane.addEventListener("dragleave", () => dropPane.classList.remove("drag-over"));
dropPane.addEventListener("drop", event => {
    event.preventDefault();
    dropPane.classList.remove("drag-over");
    submitRecordingUpload(event.dataTransfer.files);
});
