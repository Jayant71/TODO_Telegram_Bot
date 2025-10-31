import json
import os
from pathlib import Path
from typing import List, Optional, Dict, Any
from datetime import datetime
from langchain.tools import BaseTool
from langchain.tools import tool
from pydantic import BaseModel, Field

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)


class TodoInput(BaseModel):
    """Input schema for adding a todo."""
    title: str = Field(description="Title of the todo item")
    description: Optional[str] = Field(
        None, description="Description of the todo item")
    priority: Optional[str] = Field(
        "medium", description="Priority: low, medium, or high")


class TodoUpdateInput(BaseModel):
    """Input schema for updating a todo."""
    todo_id: str = Field(description="ID of the todo item to update")
    title: Optional[str] = Field(None, description="New title")
    description: Optional[str] = Field(None, description="New description")
    priority: Optional[str] = Field(
        None, description="New priority: low, medium, or high")
    completed: Optional[bool] = Field(
        None, description="Mark as completed or not")


class TodoIdInput(BaseModel):
    """Input schema for todo ID operations."""
    todo_id: str = Field(description="ID of the todo item")


class TodoManager:
    """Manager class to handle TODO operations with JSON storage."""

    def __init__(self, user_id: str):
        self.user_id = user_id
        self.user_file = DATA_DIR / f"todos_{user_id}.json"
        self._ensure_file_exists()

    def _ensure_file_exists(self):
        """Create the JSON file if it doesn't exist."""
        if not self.user_file.exists():
            self._save_todos([])

    def _load_todos(self) -> List[Dict[str, Any]]:
        """Load todos from JSON file."""
        with open(self.user_file, 'r') as f:
            return json.load(f)

    def _save_todos(self, todos: List[Dict[str, Any]]):
        """Save todos to JSON file."""
        with open(self.user_file, 'w') as f:
            json.dump(todos, f, indent=2)

    def add_todo(self, title: str, description: Optional[str] = None,
                 priority: str = "medium") -> Dict[str, Any]:
        """Add a new todo item."""
        todos = self._load_todos()
        todo_id = str(len(todos) + 1)

        todo = {
            "id": todo_id,
            "title": title,
            "description": description or "",
            "priority": priority,
            "completed": False,
            "created_at": datetime.now().isoformat(),
            "updated_at": datetime.now().isoformat()
        }

        todos.append(todo)
        self._save_todos(todos)
        return todo

    def get_todos(self, show_completed: bool = False) -> List[Dict[str, Any]]:
        """Get all todos, optionally filtering completed ones."""
        todos = self._load_todos()
        if not show_completed:
            todos = [t for t in todos if not t.get("completed", False)]
        return todos

    def get_todo(self, todo_id: str) -> Optional[Dict[str, Any]]:
        """Get a specific todo by ID."""
        todos = self._load_todos()
        for todo in todos:
            if todo["id"] == todo_id:
                return todo
        return None

    def update_todo(self, todo_id: str, **kwargs) -> Optional[Dict[str, Any]]:
        """Update a todo item."""
        todos = self._load_todos()

        for todo in todos:
            if todo["id"] == todo_id:
                for key, value in kwargs.items():
                    if value is not None:
                        todo[key] = value
                todo["updated_at"] = datetime.now().isoformat()
                self._save_todos(todos)
                return todo
        return None

    def delete_todo(self, todo_id: str) -> bool:
        """Delete a todo item."""
        todos = self._load_todos()
        original_length = len(todos)
        todos = [t for t in todos if t["id"] != todo_id]

        if len(todos) < original_length:
            self._save_todos(todos)
            return True
        return False

    def mark_completed(self, todo_id: str) -> Optional[Dict[str, Any]]:
        """Mark a todo as completed."""
        return self.update_todo(todo_id, completed=True)


class AddTodoTool(BaseTool):
    """Tool to add a new TODO item."""
    name: str = "add_todo"
    description: str = "Add a new TODO item. Args: title (str), description (optional str), priority (optional str: low|medium|high). Returns a confirmation message with the new item's ID."
    args_schema: type[BaseModel] = TodoInput
    user_id: str = Field(default="default")

    def _run(self, title: str, description: Optional[str] = None,
             priority: Optional[str] = "medium") -> str:
        manager = TodoManager(self.user_id)
        if priority not in {"low", "medium", "high"}:
            priority = "medium"
        todo = manager.add_todo(title, description, priority)
        return f"Added TODO: {todo['title']} (ID: {todo['id']}, Priority: {todo['priority']})"


class ListTodosTool(BaseTool):
    """Tool to list TODO items for a user."""
    name: str = "list_todos"
    description: str = "List TODO items for a user. By default returns only pending todos; include completed if requested by using the manager directly. Returns a human-readable string."
    user_id: str = Field(default="default")

    def _run(self) -> str:
        manager = TodoManager(self.user_id)
        todos = manager.get_todos(show_completed=False)

        if not todos:
            return "No pending TODOs found."

        result = "📝 Your TODOs:\n\n"
        for todo in todos:
            status = "✅" if todo.get("completed") else "⏳"
            priority_emoji = {"high": "🔴", "medium": "🟡", "low": "🟢"}.get(
                todo.get("priority", "medium"), "⚪")
            result += f"{status} {priority_emoji} [{todo['id']}] {todo['title']}\n"
            if todo.get("description"):
                result += f"   {todo['description']}\n"
        return result


class CompleteTodoTool(BaseTool):
    """Tool to mark a TODO item completed by ID.

    Args: todo_id (str). Returns a confirmation message or an error message if not found.
    """
    name: str = "complete_todo"
    description: str = "Mark a TODO item completed by its ID. Returns confirmation or not-found message."
    args_schema: type[BaseModel] = TodoIdInput
    user_id: str = Field(default="default")

    def _run(self, todo_id: str) -> str:
        manager = TodoManager(self.user_id)
        todo = manager.mark_completed(todo_id)

        if todo:
            return f"✅ Completed TODO: {todo['title']}"
        return f"❌ TODO with ID {todo_id} not found."


class DeleteTodoTool(BaseTool):
    """Tool to delete a TODO item by ID.

    Args: todo_id (str). Returns a status message indicating success or failure.
    """
    name: str = "delete_todo"
    description: str = "Delete a TODO item by its ID. Returns a status message indicating success or failure."
    args_schema: type[BaseModel] = TodoIdInput
    user_id: str = Field(default="default")

    def _run(self, todo_id: str) -> str:
        manager = TodoManager(self.user_id)
        if manager.delete_todo(todo_id):
            return f"🗑️ Deleted TODO with ID: {todo_id}"
        return f"❌ TODO with ID {todo_id} not found."


class UpdateTodoTool(BaseTool):
    """Tool to update fields on a TODO item.

    Args: todo_id (str), optional title, description, priority, completed. Returns confirmation or not-found message.
    """
    name: str = "update_todo"
    description: str = "Update a TODO item's fields (title, description, priority, completed). Returns confirmation or not-found message."
    args_schema: type[BaseModel] = TodoUpdateInput
    user_id: str = Field(default="default")

    def _run(self, todo_id: str, title: Optional[str] = None,
             description: Optional[str] = None, priority: Optional[str] = None,
             completed: Optional[bool] = None) -> str:
        manager = TodoManager(self.user_id)
        updates = {k: v for k, v in {"title": title, "description": description,
                                     "priority": priority, "completed": completed}.items()
                   if v is not None}

        todo = manager.update_todo(todo_id, **updates)
        if todo:
            return f"✏️ Updated TODO: {todo['title']}"
        return f"❌ TODO with ID {todo_id} not found."


def get_todo_tools(user_id: str = "default") -> List[BaseTool]:
    """Get all TODO tools configured for a specific user."""
    return [
        AddTodoTool(user_id=user_id),
        ListTodosTool(user_id=user_id),
        CompleteTodoTool(user_id=user_id),
        DeleteTodoTool(user_id=user_id),
        UpdateTodoTool(user_id=user_id)
    ]
