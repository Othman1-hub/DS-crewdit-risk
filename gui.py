import tkinter as tk
from threading import Thread
from tkinter import scrolledtext

from agent import ask

FONT = ("Segoe UI", 11)

history = []


def show(text, style=None):
    chat.config(state="normal")
    chat.insert("end", text + "\n", style)
    chat.config(state="disabled")
    chat.see("end")


def set_busy(busy):
    state = "disabled" if busy else "normal"
    send_button.config(state=state)
    new_button.config(state=state)
    status.config(text="Thinking..." if busy else "")


def send(event=None):
    question = entry.get().strip()
    if not question or str(send_button["state"]) == "disabled":
        return

    entry.delete(0, "end")
    show("\nYou: " + question, "you")
    set_busy(True)
    reply = {}

    def work():
        try:
            reply["state"] = ask(question, history)
        except Exception as error:
            reply["error"] = str(error)

    thread = Thread(target=work, daemon=True)
    thread.start()
    wait_for_reply(thread, reply)


def wait_for_reply(thread, reply):
    if thread.is_alive():
        window.after(100, wait_for_reply, thread, reply)
        return

    if "error" in reply:
        show("Something went wrong: " + reply["error"])
        show("Check that Ollama and Neo4j are running.")
    else:
        state = reply["state"]
        used = [result["tool"] for result in state["results"]]
        if used:
            show("Tools used: " + ", ".join(used), "tools")
        show("Assistant: " + state["messages"][-1].content)

    set_busy(False)
    entry.focus()


def new_applicant():
    history.clear()
    chat.config(state="normal")
    chat.delete("1.0", "end")
    chat.config(state="disabled")
    show("Ask about your credit risk, lending rules or what a loan needs.")


window = tk.Tk()
window.title("Credit Risk Assistant")
window.geometry("760x620")

bottom = tk.Frame(window)
bottom.pack(side="bottom", fill="x", padx=10, pady=(0, 10))

entry = tk.Entry(bottom, font=FONT)
entry.pack(side="left", fill="x", expand=True, ipady=5)
entry.bind("<Return>", send)

send_button = tk.Button(bottom, text="Send", font=FONT, width=8, command=send)
send_button.pack(side="left", padx=(8, 0))

new_button = tk.Button(bottom, text="New applicant", font=FONT, command=new_applicant)
new_button.pack(side="left", padx=(8, 0))

status = tk.Label(window, font=("Segoe UI", 9), fg="gray", anchor="w")
status.pack(side="bottom", fill="x", padx=10)

chat = scrolledtext.ScrolledText(window, wrap="word", font=FONT, padx=10, pady=10, state="disabled")
chat.pack(fill="both", expand=True, padx=10, pady=(10, 0))
chat.tag_config("you", foreground="#1c4e80", font=("Segoe UI", 11, "bold"))
chat.tag_config("tools", foreground="gray", font=("Segoe UI", 9))

new_applicant()
entry.focus()

if __name__ == "__main__":
    window.mainloop()
