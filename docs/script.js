const tabs = [...document.querySelectorAll('[role="tab"]')];
const demoImage = document.querySelector('#demo-image');
const demoCaption = document.querySelector('#demo-caption');

tabs.forEach((tab, index) => {
  tab.addEventListener('click', () => selectTab(tab));
  tab.addEventListener('keydown', (event) => {
    if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
    event.preventDefault();
    const delta = event.key === 'ArrowRight' ? 1 : -1;
    const next = tabs[(index + delta + tabs.length) % tabs.length];
    selectTab(next);
    next.focus();
  });
});

function selectTab(selected) {
  tabs.forEach(tab => tab.setAttribute('aria-selected', String(tab === selected)));
  demoImage.src = selected.dataset.image;
  demoCaption.textContent = selected.dataset.caption;
}

document.querySelector('.copy-button')?.addEventListener('click', async (event) => {
  const button = event.currentTarget;
  const target = document.getElementById(button.dataset.copyTarget);
  try {
    await navigator.clipboard.writeText(target.innerText);
    button.textContent = 'Copied';
    window.setTimeout(() => { button.textContent = 'Copy BibTeX'; }, 1600);
  } catch {
    button.textContent = 'Select and copy';
  }
});
