const chatBox = document.getElementById('chatBox');
const userInput = document.getElementById('userInput');
const btnSend = document.getElementById('btnSend');
const btnClear = document.getElementById('btnClear');

let messages = [
  {
    role: 'system',
    content:
      'You are an internal HR knowledge assistant. Be clear, concise, and use only provided context.'
  }
];

function appendMessage(role, text) {
  const row = document.createElement('div');
  row.className = `msg ${role}`;

  const bubble = document.createElement('div');
  bubble.className = 'bubble';
  bubble.textContent = text;

  row.appendChild(bubble);
  chatBox.appendChild(row);
  chatBox.scrollTop = chatBox.scrollHeight;
}

async function sendMessage() {
  const text = userInput.value.trim();
  if (!text) return;

  appendMessage('user', text);
  messages.push({ role: 'user', content: text });

  userInput.value = '';
  userInput.focus();

  const loadingId = `loading-${Date.now()}`;
  const loadingRow = document.createElement('div');
  loadingRow.className = 'msg bot';
  loadingRow.id = loadingId;

  const loadingBubble = document.createElement('div');
  loadingBubble.className = 'bubble';
  loadingBubble.textContent = 'Thinking...';
  loadingRow.appendChild(loadingBubble);
  chatBox.appendChild(loadingRow);
  chatBox.scrollTop = chatBox.scrollHeight;

  try {
    const res = await fetch('/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ messages })
    });

    const data = await res.json();
    const reply = (data && data.reply) ? data.reply : 'No reply received.';

    const row = document.getElementById(loadingId);
    if (row) row.remove();

    appendMessage('bot', reply);
    messages.push({ role: 'assistant', content: reply });
  } catch (err) {
    const row = document.getElementById(loadingId);
    if (row) row.remove();

    appendMessage('bot', 'Error: Unable to reach backend. Make sure Ollama + Flask are running.');
  }
}

function clearChat() {
  chatBox.innerHTML = '';
  messages = [
    {
      role: 'system',
      content:
        'You are an internal HR knowledge assistant. Be clear, concise, and use only provided context.'
    }
  ];
  appendMessage('bot', 'Chat cleared. Ask me anything!');
}

btnSend.addEventListener('click', sendMessage);
btnClear.addEventListener('click', clearChat);

userInput.addEventListener('keydown', (e) => {
  if (e.key === 'Enter') sendMessage();
});

appendMessage('bot', 'Hello! I am your Legal and Compliance Document Audit KB assistant running locally via Ollama. Ask me anything.');
