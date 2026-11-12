"""The assistant's tools, served over the Model Context Protocol.

Import from the submodules (``knowledge_base``, ``ticketing``, ``client``).
This package file stays empty of imports on purpose: the MCP SDK takes about
half a second to load, and commands that do not use it should not pay for it.
"""

#: The servers this project provides, by the name used on the command line.
SERVERS: tuple[str, ...] = ("knowledge-base", "ticketing")
