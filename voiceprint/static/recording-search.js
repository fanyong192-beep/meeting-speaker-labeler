const searchInput = document.querySelector('#recording-search');
const searchForm = searchInput.form;
let searchTimer;
let searchRequest;

function highlightSearch(query, scroll) {
    document.querySelectorAll('mark.search-match').forEach(mark => mark.replaceWith(mark.textContent));
    let first;
    if (query) {
        const escaped = query.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
        const pattern = new RegExp(escaped, 'gi');
        document.querySelectorAll('.section-content > p').forEach(paragraph => {
            const text = paragraph.textContent;
            const fragment = document.createDocumentFragment();
            let offset = 0;
            for (const match of text.matchAll(pattern)) {
                fragment.append(text.slice(offset, match.index));
                const mark = document.createElement('mark');
                mark.className = 'search-match';
                mark.textContent = match[0];
                fragment.append(mark);
                first ||= mark;
                offset = match.index + match[0].length;
            }
            fragment.append(text.slice(offset));
            paragraph.replaceChildren(fragment);
        });
    }
    if (scroll && first) first.closest('.section-row').scrollIntoView({block: 'center'});
}

async function updateSearch() {
    const query = searchInput.value.trim();
    const url = new URL(window.location.href);
    if (query) url.searchParams.set('q', query);
    else url.searchParams.delete('q');
    history.replaceState(null, '', url);
    highlightSearch(query, false);
    searchRequest?.abort();
    searchRequest = new AbortController();
    try {
        const response = await fetch(`/recordings/search?${new URLSearchParams({q: query})}`, {signal: searchRequest.signal});
        if (!response.ok) throw new Error();
        const page = new DOMParser().parseFromString(await response.text(), 'text/html');
        document.querySelector('.recording-rows').replaceWith(page.querySelector('.recording-rows'));
        const summaryCount = document.querySelector('.recording-list > summary small');
        summaryCount.textContent = window.uiText("{value0} 条", {value0: document.querySelectorAll('.recording-row').length});
        const selected = Array.from(document.querySelectorAll('.recording-row')).find(row => new URL(row.href).pathname === url.pathname);
        selected?.setAttribute('aria-current', 'page');
    } catch (error) {
        if (error.name !== 'AbortError') searchForm.submit();
    }
}
searchInput.addEventListener('input', () => {
    searchRequest?.abort();
    clearTimeout(searchTimer);
    if (!searchInput.value.trim()) highlightSearch('', false);
    searchTimer = setTimeout(updateSearch, 180);
});
searchForm.addEventListener('submit', event => {
    event.preventDefault();
    clearTimeout(searchTimer);
    updateSearch();
});
highlightSearch(new URL(window.location.href).searchParams.get('q')?.trim(), true);
