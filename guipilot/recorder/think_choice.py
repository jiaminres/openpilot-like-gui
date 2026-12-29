"""Shared two-way thought-opening policy editor for annotated child tasks."""
import tkinter as tk

from .theme import FONT, MUTED, SUBTLE, SURFACE


class ThinkChoice(tk.Frame):
    def __init__(self, parent, variable, command):
        super().__init__(parent, bg=SURFACE)
        self.variable = variable
        self.buttons = []
        for i, (caption, fg, bg) in enumerate((
            ("鼓励思考", "#07695F", "#D8F6EB"), ("抑制思考", "#925409", "#FFEAC9")
        )):
            button = tk.Radiobutton(
                self, text=caption, value=not i, variable=variable, command=command,
                indicatoron=False, relief="flat", offrelief="flat", bd=0, highlightthickness=0,
                font=(FONT, -13, "bold"), fg=fg, bg=SUBTLE, selectcolor=bg, activebackground=bg,
                activeforeground=fg, disabledforeground=MUTED, padx=11, pady=4, cursor="hand2")
            button.pack(side="left", padx=(0, 4))
            self.buttons.append(button)

    def set_enabled(self, enabled):
        for button in self.buttons:
            button.configure(state="normal" if enabled else "disabled", cursor="hand2" if enabled else "arrow")

    def invoke(self):
        # Tree cell click and Space switch to the other explicit choice.
        self.buttons[int(self.variable.get())].invoke()
