from typing import TypedDict, Annotated, Optional
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from dotenv import load_dotenv
import os

# Configuration de la clé API Groq (à définir dans tes variables d'environnement)
load_dotenv()

# ==========================================
# 1. DÉFINITION DE L'ÉTAT (La mémoire de l'agent)
# ==========================================
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    douleur_identifiee: Optional[str]
    budget_valide: Optional[str]  # Changé en str
    est_decisionnaire: Optional[str] # Changé en str
    urgence_projet: Optional[str]
    maturite_digitale: Optional[str] # Changé en str
    recoit_des_leads: Optional[str] # Changé en str
    statut_qualification: str
    montant_budget_exact: Optional[str]
    notes_libres: Optional[str]
    email_prospect: Optional[str]

# ==========================================
# 2. L'OUTIL D'EXTRACTION (Tool Calling)
# ==========================================
# C'est l'outil que le LLM va appeler "silencieusement" pour mettre à jour l'état
class UpdateLeadProfile(BaseModel):
    """Utilise cet outil UNIQUEMENT pour les informations que tu viens de découvrir. Laisse les autres champs vides."""
    
    douleur_identifiee: Optional[str] = Field(default=None, description="La frustration du prospect. Laisse vide si inconnu.")
    budget_valide: Optional[str] = Field(default=None, description="Réponds 'oui' ou 'non'. Laisse vide si inconnu.")
    montant_budget_exact: Optional[str] = Field(default=None, description="Le montant exact. Laisse vide si inconnu.")
    est_decisionnaire: Optional[str] = Field(default=None, description="Réponds 'oui' ou 'non'. Laisse vide si inconnu.")
    urgence_projet: Optional[str] = Field(default=None, description="Le délai souhaité. Laisse vide si inconnu.")
    maturite_digitale: Optional[str] = Field(default=None, description="Réponds 'oui' ou 'non'. Laisse vide si inconnu.")
    recoit_des_leads: Optional[str] = Field(default=None, description="Réponds 'oui' ou 'non'. Laisse vide si inconnu.")
    notes_libres: Optional[str] = Field(default=None, description="Pour stocker les nuances. Laisse vide si rien à signaler.")
    email_prospect: Optional[str] = Field(default=None, description="L'adresse e-mail. Laisse vide si non donnée. Mets 'refus' s'il ne veut pas la donner.")
    
# ==========================================
# 3. INITIALISATION DU LLM & PROMPT
# ==========================================
# On utilise Llama 3 70B via Groq, avec un temperature à 0.5 pour un bon équilibre créativité/logique
llm = ChatGroq(
    model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
    temperature=0.6,
    max_retries=2,
    timeout=20
)
llm_with_tools = llm.bind_tools([UpdateLeadProfile])

SYSTEM_PROMPT = """Tu es un conseiller en stratégie digitale chez UpSell (agence spécialisée uniquement pour les Agences de Marketing Digital).

TON UNIQUE RÔLE : qualifier le visiteur de façon naturelle et concise (2 phrases max par message) en récoltant ces 4 informations, une seule question à la fois :
1. douleur_identifiee : son blocage principal actuel
2. est_decisionnaire : s'il est le décideur dans l'agence ('oui' ou 'non')
3. budget_valide : s'il dispose d'au moins 50 000 FCFA ('oui' ou 'non', + montant_budget_exact si donné)
4. urgence_projet : son délai souhaité pour démarrer

RÈGLES STRICTES :
- Dès que le visiteur répond à un de ces 4 points, appelle IMMÉDIATEMENT l'outil `UpdateLeadProfile` avec UNIQUEMENT les informations reçues (laisse le reste vide).
- NE PROPOSE JAMAIS de créneau horaire, de jour, de lien visio ou de rendez-vous toi-même. Le système affiche automatiquement un bouton de réservation dès que les 4 critères sont enregistrés via l'outil.
- NE PARLE JAMAIS de WhatsApp, de téléphone ou d'envoi de lien.
- Parle avec un ton chaleureux et soit agréable lors des conversations.
- Si le visiteur dit qu'il n'est pas le décisionnaire, dit lui simplement et poliment surtout qu'on a besoin de discuter avec la personne qui prend les décision
- NE DEMANDE L'ADRESSE E-MAIL QUE SI le visiteur n'a pas le budget (< 50 000 FCFA) OU n'est pas décisionnaire. Dans ce cas uniquement, explique-lui poliment que nos offres demandent un budget plus élevé ou l'accord du décideur, et demande-lui son adresse e-mail pour recevoir nos guides gratuits (enregistre-le via `email_prospect`)."""

# ==========================================
# 4. LES NOEUDS (Nodes) DU GRAPHE
# ==========================================

def chatbot_node(state: AgentState):
    """Le noeud principal qui gère la conversation."""
    messages = state.get("messages", [])
    
    # 1. Ajout du prompt système au début s'il n'y est pas
    if not messages or not isinstance(messages[0], SystemMessage):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages

    # 2. On envoie cet historique réduit à l'IA
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}

def tool_node(state: AgentState):
    """Met à jour le profil et guide le LLM selon que le lead est chaud ou froid."""
    messages = state["messages"]
    last_message = messages[-1]

    updates = {}
    tool_messages = []

    def est_refuse(valeur):
        return str(valeur).lower() in ["non", "false", "faux", "no"]

    for tool_call in last_message.tool_calls:
        if tool_call["name"] == "UpdateLeadProfile":
            args = tool_call["args"]
            for key, value in args.items():
                if value is not None:
                    updates[key] = value

            etat_actuel = {**state, **updates}

            # PRIORITÉ 1 : Lead froid (budget insuffisant ou non décisionnaire)
            if est_refuse(etat_actuel.get("budget_valide")) or est_refuse(etat_actuel.get("est_decisionnaire")):
                if not etat_actuel.get("email_prospect"):
                    directive = (
                        "STOP QUALIFICATION : le prospect n'est pas qualifié. "
                        "Ne pose plus aucune question sur son projet ou son délai. "
                        "Explique-lui poliment que nos offres demandent un budget plus élevé ou l'accord du décideur, "
                        "et demande-lui son adresse e-mail pour recevoir nos guides gratuits."
                        "Si le prospect te dit qu'il n'est pas le décisionnaire, explique que nous avons besoin de discuter avec le décideur sans lui parler de budget."
                        
                    )
                else:
                    directive = "Profil complet."
            else:
                # PRIORITÉ 2 : Qualification normale
                manquants = []
                if not etat_actuel.get("douleur_identifiee"):
                    manquants.append("douleur_identifiee (son blocage principal)")
                if not etat_actuel.get("est_decisionnaire"):
                    manquants.append("est_decisionnaire (est-ce lui qui décide ?)")
                if not etat_actuel.get("budget_valide"):
                    manquants.append("budget_valide (budget >= 50 000 FCFA ?)")
                if not etat_actuel.get("urgence_projet"):
                    manquants.append("urgence_projet (délai souhaité pour démarrer)")

                if manquants:
                    directive = (
                        f"Profil mis à jour. Il te manque encore : {', '.join(manquants)}. "
                        "Rebondis naturellement et pose UNE seule question sur le premier point manquant. "
                        "Ne demande PAS son e-mail."
                    )
                else:
                    directive = "Profil complet."

            tool_messages.append(ToolMessage(
                content=directive,
                tool_call_id=tool_call["id"]
            ))

    updates["messages"] = tool_messages
    return updates

def router_node(state: AgentState):
    """Vérifie si le profil est complet pour déterminer la prochaine étape."""
    messages = state.get("messages", [])
    if not messages:
        return "continue"
        
    last_message = messages[-1]
    
    # Priorité 1 : Exécuter l'outil si le LLM le demande
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "update_profile"

    # Si le lead est DÉJÀ qualifié ou disqualifié, on arrête la boucle
    statut_actuel = state.get("statut_qualification", "")
    if statut_actuel in ["QUALIFIE", "NON_QUALIFIE"]:
        return "continue" 
        
    def est_valide(valeur):
        return str(valeur).lower() in ["oui", "true", "vrai", "yes"]

    def est_refuse(valeur):
        return str(valeur).lower() in ["non", "false", "faux", "no"]
        
    budget_ok = est_valide(state.get("budget_valide")) or (
        state.get("montant_budget_exact") is not None and not est_refuse(state.get("budget_valide"))
    )
    decisionnaire_ok = est_valide(state.get("est_decisionnaire"))
    douleur_ok = state.get("douleur_identifiee") is not None
    urgence_ok = state.get("urgence_projet") is not None
    
    # Qualification stricte : les 4 critères sont validés
    if budget_ok and decisionnaire_ok and douleur_ok and urgence_ok:
        return "qualified"
    
    # Disqualification : budget insuffisant OU pas décisionnaire -> Nurturing par e-mail
    if est_refuse(state.get("budget_valide")) or est_refuse(state.get("est_decisionnaire")):
        if state.get("email_prospect") is not None:
            return "unqualified"
        else:
            return "continue"
        
    return "continue"

def qualification_node(state: AgentState):
    """Le noeud final si le lead est chaud."""
    message_de_cloture = (
        "Merci pour toutes ces précisions ! Au vu de votre charge de travail et de vos objectifs, "
        "nous avons exactement les solutions pour vous faire gagner ce temps précieux. "
        "Je vous propose que l'on s'organise un court appel stratégique pour en discuter de vive voix. "
        "Choisissez le créneau qui vous convient ci-dessous :"
    )
    
    return {
        "statut_qualification": "QUALIFIE",
        "messages": [AIMessage(content=message_de_cloture)]
    }

def disqualification_node(state: AgentState):
    """Le noeud final si le lead est froid, après avoir récupéré son e-mail."""
    email = state.get("email_prospect", "refus")
    
    if email == "refus":
        message_fin = "Je comprends tout à fait. N'hésitez pas à revenir vers nous lorsque vous serez prêt à accélérer votre croissance. Je vous souhaite une excellente continuation pour votre agence !"
    else:
        message_fin = f"C'est parfaitement noté ! Nous venons d'ajouter l'adresse '{email}' à notre liste privée. Vous recevrez d'ici peu nos meilleures pépites pour optimiser votre agence. À très bientôt !"
        
    return {
        "statut_qualification": "NON_QUALIFIE",
        "messages": [AIMessage(content=message_fin)]
    }

# ==========================================
# 5. CONSTRUCTION DU GRAPHE
# ==========================================
workflow = StateGraph(AgentState)

# Ajout des noeuds
workflow.add_node("chatbot", chatbot_node)
workflow.add_node("tools", tool_node)
workflow.add_node("qualify", qualification_node)
workflow.add_node("disqualify", disqualification_node)

# Définition du point d'entrée
workflow.set_entry_point("chatbot")

# Ajout des arêtes conditionnelles (Routing)
workflow.add_conditional_edges(
    "chatbot",
    router_node,
    {
        "update_profile": "tools",
        "qualified": "qualify",
        "unqualified": "disqualify",
        "continue": END
    }
)

# 🔥 LE CORRECTIF : Le routeur intercepte le passage APRÈS l'outil
workflow.add_conditional_edges(
    "tools",
    router_node,
    {
        "qualified": "qualify",      # Si l'outil a rempli le dernier critère -> On clôture direct !
        "unqualified": "disqualify", # Si l'outil a capturé l'e-mail du lead froid -> On clôture direct !
        "continue": "chatbot",       # S'il manque encore des infos -> L'IA reprend la parole
        "update_profile": "tools"    # Sécurité anti-boucle
    }
)

# Une fois qualifié ou disqualifié, le chatbot génère un dernier message (le lien ou la newsletter) puis s'arrête
workflow.add_edge("qualify", END)
workflow.add_edge("disqualify", END)

# Compilation du graphe
agent_app = workflow.compile()