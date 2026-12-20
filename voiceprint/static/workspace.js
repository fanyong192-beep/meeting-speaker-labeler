const recordingList = document.querySelector(".recording-list");
if (window.matchMedia("(max-width: 650px)").matches) recordingList.open = false;
const titleEditor = document.querySelector(".recording-title");
if (titleEditor) {
    titleEditor.addEventListener("toggle", () => {
        if (titleEditor.open) {
            const input = titleEditor.querySelector("input[name=title]");
            input.focus();
            input.select();
        }
    });
}
const reanalysisDialog = document.getElementById("reanalysis-dialog");
if (reanalysisDialog) {
    document.getElementById("open-reanalysis").addEventListener("click", () => {
        reanalysisDialog.showModal();
    });
    document.getElementById("cancel-reanalysis").addEventListener("click", () => {
        reanalysisDialog.close();
    });
}
const deleteForm = document.querySelector("[data-delete-recording]");
const deleteDialog = document.querySelector("#delete-recording-dialog");
if (deleteForm && deleteDialog) {
    deleteForm.addEventListener("submit", (event) => {
        event.preventDefault();
        deleteDialog.showModal();
    });
    deleteDialog.querySelector("[data-cancel-delete]").addEventListener("click", () => {
        deleteDialog.close();
    });
    deleteDialog.querySelector("[data-confirm-delete]").addEventListener("click", () => {
        deleteDialog.querySelector("[data-confirm-delete]").disabled = true;
        deleteForm.submit();
    });
}
