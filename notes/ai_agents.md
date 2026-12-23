# Types of AI agents

Simple reflex agent: chooses an action from the current percept only, using condition-action rules. It has no memory, so it works well only when the environment is fully observable.

Model-based reflex agent: keeps an internal state that tracks parts of the world it cannot see right now. This helps in partially observable environments.

Goal-based agent: knows which goal it wants to reach and chooses actions that lead there. It can combine several actions and is more flexible than a reflex agent.

Utility-based agent: uses a utility function to measure how good each outcome is. It is useful when goals conflict or when success is uncertain.

Learning agent: improves from experience. Its parts are the learning element, the performance element, the critic and the problem generator.
