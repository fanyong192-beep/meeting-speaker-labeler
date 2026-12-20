const uiMessages = JSON.parse(document.getElementById('ui-messages').textContent);
window.uiText = (key, values = {}) => {
    const entry = uiMessages[key] ?? key;
    const template = typeof entry === 'string' ? entry : (values[entry.count] === 1 ? entry.one : entry.other);
    return template.replace(/\{(\w+)\}/g, (match, name) => String(values[name] ?? match));
};
