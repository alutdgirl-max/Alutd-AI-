# What We Need From You — Account Setup (US)

To run the AI features (chatbot, image analysis, virtual try-on, video
generation) on **your own accounts**, we need you to open two provider
accounts and share a few credentials. Below is every item, **why it's
required**, and who provides it. Sign-up is online and instant — no approval
wait.

> Please share any keys/files through a **password manager (e.g. 1Password)**
> or an encrypted note — **not plain email or chat**. These are secrets.

---

## 1) OpenAI  (powers the chatbots, image analysis, transcription)

| # | What you provide | Why it's required |
|---|---|---|
| 1 | **Company / work email** | Creates and owns the OpenAI account; all logins, billing receipts, and security alerts go here. |
| 2 | **US credit/debit card** | OpenAI API is pay‑as‑you‑go. The card is charged monthly based on usage. A card is mandatory to enable paid API access (the free tier cannot be used in production). |
| 3 | **Phone number** | OpenAI requires phone (OTP) verification at sign‑up to activate the account. |
| 4 | **US billing address** | Appears on the invoice and determines applicable US sales tax. |
| 5 | **EIN / Business Tax ID** *(optional)* | Only if you want business invoices or tax‑exempt billing. Not needed to sign up. |
| 6 | **Access for us** — invite our email to your OpenAI **Org** *or* send us an **API key** | So we can connect the app to your account. Nothing runs without this key. |

**What we collect from this:** `OPENAI_API_KEY`.
**Sign‑up:** https://platform.openai.com → *Settings → Billing* (add card) → *API keys*.

---

## 2) Google Cloud + AI Studio  (powers virtual try‑on and video generation)

Google has **two billing sides** — Google Cloud (for try‑on) and AI Studio
(for video). Both use the same card, but the video side needs a small prepaid
top‑up.

| # | What you provide | Why it's required |
|---|---|---|
| 1 | **Google account (company email)** | Owns the Google Cloud project and AI Studio; the identity for all Google AI services. |
| 2 | **US credit/debit card** | Google Cloud is pay‑as‑you‑go; the card is charged for try‑on (Vertex AI) usage, and is also used to buy the video credits below. |
| 3 | **Phone number** | Google requires phone (OTP) verification at sign‑up. |
| 4 | **US billing address** | Invoice + US sales tax. |
| 5 | **Upgrade billing to a PAID account** | The free trial credit does **not** cover the AI video model. A full paid account is required for it to work. |
| 6 | **Buy $10+ prepaid credits in AI Studio** | The AI video (Veo) runs off a **separate prepaid wallet** in AI Studio — Google Cloud credits do not apply to it. Video will not generate with a $0 balance. |
| 7 | **EIN / Business Tax ID** *(optional)* | Business invoices only. Not required to sign up. |
| 8 | **Access for us** — add our email as **Owner** on the project *or* create + send the items below | So we can enable the AI service, create the login key, and connect the app. |
| 9 | **Allow key creation (if your org blocks it)** | Some company Google orgs block "service account keys" by policy. If so, an admin must allow it (or we use a keyless login). Otherwise we can't generate the app's Google login. |

**What we collect from this:** a **service‑account key file** (`.json`),
`GCP_PROJECT_ID`, and a **Gemini API key** (from AI Studio).
**Sign‑up:** https://console.cloud.google.com → *Billing*; and
https://aistudio.google.com/apikey → *Billing → Buy credits*.

---

## 3) Summary — the 4 things we ultimately need

Once the accounts exist, we only need these values from you to go live:

| Credential | From | Used by the app for |
|---|---|---|
| `OPENAI_API_KEY` | OpenAI | Buyer/seller chat, image analysis, descriptions, transcription |
| Service‑account **`.json` key** | Google Cloud | Virtual try‑on (Vertex AI) |
| `GCP_PROJECT_ID` | Google Cloud | Identifies your Google project |
| `GEMINI_API_KEY` | AI Studio | Video generation (Veo) |

---

## 4) Two ways to do the setup

- **You grant us access** (recommended): add our email as **Owner** on the
  Google project and invite us to your OpenAI org. You only add the cards and
  buy the video credits; we do the rest.
- **You set it up** and send us the 4 credentials above (we'll provide
  step‑by‑step instructions).

## 5) Quick checklist for you
- [ ] Company email ready
- [ ] US card ready (for both OpenAI and Google)
- [ ] Phone + billing address for verification
- [ ] OpenAI account created + card added
- [ ] Google Cloud account created + upgraded to **paid**
- [ ] **$10 credits bought in AI Studio**
- [ ] Access granted to us **or** the 4 credentials sent (securely)
