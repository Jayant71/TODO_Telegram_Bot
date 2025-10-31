import os
import logging
from typing import Dict, Any

from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, filters, ContextTypes
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
import dotenv

from tools import get_todo_tools

dotenv.load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global dictionary to store agents per user
user_agents: Dict[str, Any] = {}


def get_agent_for_user(user_id: str):
    """Get or create an agent for a specific user with their own TODO tools."""
    if user_id not in user_agents:
        llm = ChatGoogleGenerativeAI(model="gemini-flash-latest")
        tools = get_todo_tools(user_id=user_id)

        agent = create_agent(
            model=llm,
            tools=tools,
            checkpointer=InMemorySaver(),
            system_prompt=(
                "You are a helpful TODO assistant. Use the provided tools to help users manage their TODO items. "
                "You can add, list, update, complete, and delete todos. "
                "Always be friendly and confirm actions. When listing todos, use the emojis from the tool output."
                "Dont mention the internal tool names or how you use them."
                "Always understand the user's intent and provide clear, concise responses."
                "Always understand the structure of the todo items before acting on them."
            ),
        )
        user_agents[user_id] = agent
        logger.info(f"Created new agent for user {user_id}")

    return user_agents[user_id]


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle /start command."""
    await update.message.reply_text(
        "Hi! I'm your AI-powered TODO assistant. 🤖\n\n"
        "Just chat with me naturally! For example:\n"
        "- 'Add a todo to buy groceries with high priority'\n"
        "- 'Show me my todos'\n"
        "- 'Mark todo 1 as completed'\n"
        "- 'Delete todo 2'\n"
        "- 'Update todo 3 to change the title'\n\n"
        "I'll understand what you mean and help you manage your tasks!"
    )


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle all text messages using the LangChain agent."""
    if not update.message or not update.message.text:
        return

    chat_id = str(update.effective_chat.id)
    user_query = update.message.text

    logger.info(f"User {chat_id}: {user_query}")

    # Send typing indicator
    await update.message.chat.send_action("typing")

    try:
        agent = get_agent_for_user(chat_id)

        # Invoke the agent
        result = agent.invoke(
            {"messages": [{"role": "user", "content": user_query}]},
            {
                "recursion_limit": 100,
                "configurable": {"thread_id": chat_id}
            },
        )

        # Extract the assistant's response
        response = ""
        for msg in result["messages"]:
            if getattr(msg, "role", None) == "assistant" or msg.__class__.__name__ == "AIMessage":
                if msg.content:
                    response = msg.content

        if response:
            await update.message.reply_text(response)
        else:
            await update.message.reply_text("I processed your request but have nothing to report.")

    except Exception as e:
        logger.error(f"Error processing message: {e}", exc_info=True)
        await update.message.reply_text(
            f"Sorry, I encountered an error: {str(e)}\n\n"
            "Please try again or rephrase your request."
        )


def main() -> None:
    """Start the Telegram bot."""
    token = os.getenv('TELEGRAM_BOT_TOKEN')
    if not token:
        logger.error('TELEGRAM_BOT_TOKEN environment variable not set')
        print('Please set TELEGRAM_BOT_TOKEN environment variable and restart.')
        return

    google_api_key = os.getenv('GOOGLE_API_KEY')
    if not google_api_key:
        logger.error('GOOGLE_API_KEY environment variable not set')
        print('Please set GOOGLE_API_KEY environment variable and restart.')
        return

    app = ApplicationBuilder().token(token).build()

    # Add handlers
    app.add_handler(CommandHandler('start', start))
    app.add_handler(MessageHandler(
        filters.TEXT & ~filters.COMMAND, handle_message))

    logger.info('Starting AI-powered TODO bot...')
    app.run_polling()


if __name__ == '__main__':
    main()
