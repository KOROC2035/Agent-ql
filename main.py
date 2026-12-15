import os
import uuid
import json
import urllib.request
from typing import Optional, Dict, Any
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, BackgroundTasks, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

from agent import agent_app

load_dotenv()

limiter = Limiter(key_func=get_remote_address)
app = FastAPI(title="API Agent de Qualification B.A.N.T.", version="2.0")
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

frontend_url = os.getenv("FRONTEND_URL", "http://localhost:5501").rstrip("/")
allowed_origins = [
    frontend_url,
    "http://localhost:5500",
    "http://127.0.0.1:5500",
    "http://localhost:5501",
    "http://127.0.0.1:5501",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mémoire des sessions (avec drapeau anti-doublon d'e-mail)
sessions: Dict[str, Dict[str, Any]] = {}

class ChatRequest(BaseModel):
    session_id: str
    message: str = Field(..., min_length=1, max_length=1000)

class ChatResponse(BaseModel):
    response: str
    statut_qualification: str
    calendly_url: Optional[str] = None

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/new-session")
def create_session():
    session_id = str(uuid.uuid4())
    sessions[session_id] = {"state": {"messages": []}, "alert_sent": False}
    return {"session_id": session_id}

def send_lead_alert(lead_data: dict, is_qualified: bool = True):
    resend_api_key = os.getenv("RESEND_API_KEY")
    alert_to = os.getenv("SMTP_TO", "agenceupsell@gmail.com")

    if not resend_api_key:
        print("ℹ️ RESEND_API_KEY non configurée, alerte ignorée.")
        return

    if is_qualified:
        sujet = "🚀 ALERTE : Nouveau Lead Chaud"
        titre = "🚀 NOUVEAU LEAD QUALIFIÉ !"
        action = "Connecte-toi à ton agenda pour vérifier s'il a réservé son créneau d'audit."
    else:
        sujet = "❄️ ALERTE : Nouveau Lead Froid à Nurturer"
        titre = "❄️ NOUVEAU CONTACT NEWSLETTER"
        action = "Pense à l'intégrer dans ta séquence d'e-mails."

    texte = f"""{titre}

Profil du prospect :
- Douleur / Besoin : {lead_data.get('douleur_identifiee', 'Non précisé')}
- Budget exact : {lead_data.get('montant_budget_exact', 'Non précisé')}
- Décisionnaire : {lead_data.get('est_decisionnaire', 'Non précisé')}
- Urgence : {lead_data.get('urgence_projet', 'Non précisé')}
- Notes : {lead_data.get('notes_libres', 'Aucune')}

{action}"""

    payload = json.dumps({
        "from": "UpSell Bot <onboarding@resend.dev>",
        "to": [alert_to],
        "subject": sujet,
        "text": texte,
    }).encode("utf-8")

    req = urllib.request.Request(
        "https://api.resend.com/emails",
        data=payload,
        headers={
            "Authorization": f"Bearer {resend_api_key}",
            "Content-Type": "application/json",
            "User-Agent": "UpSell-BANT-Agent/2.0",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            print(f"✅ Email {'Chaud' if is_qualified else 'Froid'} envoyé (HTTP {resp.status}).")
    except Exception as e:
        print(f"❌ Erreur Resend : {e}")

@app.post("/chat", response_model=ChatResponse)
@limiter.limit("20/minute")
def chat_with_agent(request: Request, body: ChatRequest, background_tasks: BackgroundTasks):
    session_id = body.session_id

    # Si Render a redémarré, on recrée proprement la session au lieu de renvoyer 404
    if session_id not in sessions:
        sessions[session_id] = {"state": {"messages": []}, "alert_sent": False}

    try:
        session = sessions[session_id]
        current_state = session["state"]
        current_state["messages"].append(HumanMessage(content=body.message))

        new_state = agent_app.invoke(current_state)
        session["state"] = new_state

        agent_response = new_state["messages"][-1].content
        # Supprime les lignes identiques consécutives (artefact LLM)
        lines = [line.strip() for line in agent_response.splitlines() if line.strip()]
        agent_response = "\n".join(dict.fromkeys(lines))
        statut = new_state.get("statut_qualification", "EN_COURS")

        # Envoi unique de l'alerte SMTP
        if not session["alert_sent"]:
            if statut == "QUALIFIE":
                lead_info = {
                    "douleur_identifiee": new_state.get("douleur_identifiee"),
                    "montant_budget_exact": new_state.get("montant_budget_exact"),
                    "est_decisionnaire": new_state.get("est_decisionnaire"),
                    "urgence_projet": new_state.get("urgence_projet"),
                    "notes_libres": new_state.get("notes_libres"),
                }
                background_tasks.add_task(send_lead_alert, lead_info, True)
                session["alert_sent"] = True

            elif statut == "NON_QUALIFIE" and new_state.get("email_prospect") not in (None, "refus"):
                lead_froid_info = {
                    "douleur_identifiee": new_state.get("douleur_identifiee", "Inconnue"),
                    "montant_budget_exact": "BUDGET INSUFFISANT",
                    "est_decisionnaire": "N/A",
                    "urgence_projet": "NURTURING",
                    "notes_libres": f"E-mail newsletter : {new_state.get('email_prospect')}",
                }
                background_tasks.add_task(send_lead_alert, lead_froid_info, False)
                session["alert_sent"] = True
        print("🔍 ÉTAT EXTRAIT :", {k: v for k, v in new_state.items() if k != "messages"})
        print("🔍 STATUT :", statut, "| CALENDLY :", os.getenv("CALENDLY_URL"))

        return ChatResponse(
            response=agent_response,
            statut_qualification=statut,
            calendly_url=os.getenv("CALENDLY_URL") if statut == "QUALIFIE" else None,
        )

    except Exception as e:
        print(f"❌ CRASH DÉTECTÉ : {e}")
        raise HTTPException(status_code=500, detail="Une erreur interne s'est produite.")