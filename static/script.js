// When opened via Live Server (port 5500) point to the real FastAPI server
const API_BASE = window.location.port === '5500' ? 'http://localhost:8000' : '';

const chatArea    = document.getElementById('chatArea');
const promptInput = document.getElementById('promptInput');
const fileInput   = document.getElementById('fileInput');
const submitBtn   = document.getElementById('submitBtn');
const uploadBtn   = document.getElementById('uploadBtn');
const loader      = document.getElementById('loader');
const imagePreviewBar = document.getElementById('imagePreviewBar');
const previewThumb    = document.getElementById('previewThumb');
const removeImageBtn  = document.getElementById('removeImageBtn');

document.querySelector('.app-container').classList.add('dark-mode');

// ── Persistent user ID ────────────────────────────────────────────────────────
function getUserId() {
    let uid = localStorage.getItem('alutd_user_id');
    if (!uid) {
        uid = 'user_' + Math.random().toString(36).substr(2, 9) + Date.now();
        localStorage.setItem('alutd_user_id', uid);
    }
    return uid;
}

// ── Selected image (single) ───────────────────────────────────────────────────
let selectedImage = null;

uploadBtn.addEventListener('click', () => fileInput.click());

fileInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
        selectedImage = e.target.files[0];
        const reader = new FileReader();
        reader.onload = (ev) => {
            previewThumb.src = ev.target.result;
            imagePreviewBar.classList.remove('hidden');
        };
        reader.readAsDataURL(selectedImage);
    }
});

removeImageBtn.addEventListener('click', () => {
    selectedImage = null;
    fileInput.value = '';
    imagePreviewBar.classList.add('hidden');
    previewThumb.src = '';
});

// ── Submit on Enter ───────────────────────────────────────────────────────────
promptInput.addEventListener('keypress', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) handleSubmit();
});
submitBtn.addEventListener('click', handleSubmit);

// ── Main submit ───────────────────────────────────────────────────────────────
async function handleSubmit() {
    const message = promptInput.value.trim();
    if (!message && !selectedImage) return;

    const displayText = message || 'Find me something similar to this image';

    // Show user message (with image thumbnail if attached)
    if (selectedImage) {
        addImageMessage(selectedImage, message);
    } else {
        addMessage('user', message);
    }

    promptInput.value = '';
    imagePreviewBar.classList.add('hidden');
    loader.classList.remove('hidden');

    const formData = new FormData();
    formData.append('message', displayText);
    formData.append('user_id', getUserId());
    if (selectedImage) formData.append('image', selectedImage);

    try {
        const response = await fetch(`${API_BASE}/chat`, { method: 'POST', body: formData });
        const data = await response.json();

        if (response.ok) {
            addReplyMessage(data.reply, data.products);
        } else {
            addMessage('alutd', `Sorry, something went wrong: ${data.detail || 'Unknown error'}`);
        }
    } catch (err) {
        addMessage('alutd', `Network error: ${err.message}`);
    } finally {
        loader.classList.add('hidden');
        selectedImage = null;
        fileInput.value = '';
    }
}

// ── Message builders ──────────────────────────────────────────────────────────
function getTime() {
    return new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
}

function addMessage(type, text) {
    const div = document.createElement('div');
    div.className = `message ${type}`;
    div.innerHTML = `
        <div class="avatar">${type === 'alutd' ? 'A' : 'U'}</div>
        <div class="bubble">
            ${escapeHtml(text)}
            <span class="time">${getTime()}</span>
        </div>`;
    chatArea.appendChild(div);
    scrollDown();
}

function addImageMessage(file, caption) {
    const url = URL.createObjectURL(file);
    const div = document.createElement('div');
    div.className = 'message user';
    div.innerHTML = `
        <div class="avatar">U</div>
        <div class="bubble">
            ${caption ? `<p>${escapeHtml(caption)}</p>` : ''}
            <img class="uploaded-image" src="${url}" alt="uploaded">
            <span class="time">${getTime()}</span>
        </div>`;
    chatArea.appendChild(div);
    scrollDown();
}

function addReplyMessage(reply, products) {
    // Reply bubble
    const div = document.createElement('div');
    div.className = 'message alutd';
    div.innerHTML = `
        <div class="avatar">A</div>
        <div class="bubble">
            ${escapeHtml(reply)}
            <span class="time">${getTime()}</span>
        </div>`;
    chatArea.appendChild(div);

    // Product cards (if any)
    if (products && products.length > 0) {
        const grid = document.createElement('div');
        grid.className = 'product-grid';
        products.forEach(p => {
            const card = document.createElement('div');
            card.className = 'product-card';
            card.innerHTML = `
                <div class="product-img-wrap">
                    <img src="${resolveImageUrl(p.image_url)}" alt="${escapeHtml(p.name)}"
                         onerror="this.src='https://placehold.co/300x400/1a1a1a/999?text=No+Image'">
                </div>
                <div class="product-info">
                    <p class="product-name">${escapeHtml(p.name)}</p>
                    <div class="product-meta">
                        ${p.category ? `<span class="badge">${escapeHtml(p.category)}</span>` : ''}
                        ${p.price ? `<span class="product-price">$${Number(p.price).toFixed(2)}</span>` : ''}
                    </div>
                    ${p.stock ? `<span class="stock ${p.stock === 'in stock' ? 'in' : 'out'}">${escapeHtml(p.stock)}</span>` : ''}
                </div>`;
            grid.appendChild(card);
        });
        chatArea.appendChild(grid);
    }

    scrollDown();
}

function scrollDown() {
    chatArea.scrollTop = chatArea.scrollHeight;
}

// Convert relative image paths (e.g. "images/19341.jpg") to full URLs
function resolveImageUrl(url) {
    if (!url) return 'https://placehold.co/300x400/1a1a1a/999?text=No+Image';
    if (url.startsWith('http')) return url;
    return `${API_BASE}/${url.replace(/^\//, '')}`;
}

function escapeHtml(str) {
    if (!str) return '';
    return String(str)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;');
}
