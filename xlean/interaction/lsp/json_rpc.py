# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

import json
import os
import select
import threading
import time
from typing import Any, IO

from .errors import ErrorCodes, ResponseError

JSON_RPC_REQ_FORMAT = "Content-Length: {json_string_len}\r\n\r\n{json_string}"
LEN_HEADER = "Content-Length: "
TYPE_HEADER = "Content-Type: "


# TODO: add content-type


class MyEncoder(json.JSONEncoder):
    """
    Encodes an object in JSON
    """

    def default(self, o: Any):  # pylint: disable=E0202
        return o.__dict__


class JsonRpcEndpoint(object):
    """
    Thread safe JSON RPC endpoint implementation. Responsible to recieve and send JSON RPC messages, as described in the
    protocol. More information can be found: https://www.jsonrpc.org/
    """

    def __init__(self, stdin: IO, stdout: IO):
        self.stdin = stdin
        self.stdout = stdout
        self.read_lock = threading.Lock()
        self.write_lock = threading.Lock()
        self.stop_event: threading.Event | None = None

    @staticmethod
    def __add_header(json_string: str) -> str:
        """
        Adds a header for the given json string

        :param str json_string: The string
        :return: the string with the header
        """
        return JSON_RPC_REQ_FORMAT.format(
            json_string_len=len(json_string), json_string=json_string
        )

    def send_request(self, message: Any) -> None:
        """
        Sends the given message.

        :param dict message: The message to send.
        """
        json_string = json.dumps(message, cls=MyEncoder)
        jsonrpc_req = self.__add_header(json_string)
        with self.write_lock:
            self.stdin.write(jsonrpc_req.encode())
            self.stdin.flush()

    def _nonblocking_readline(self) -> str:
        line = b""
        while (self.stop_event is None) or (not self.stop_event.is_set()):
            # ready, _, _ = select.select([self.stdout], [], [], 0.1)

            #replaced with poll for larger file descriptors:
            poller = select.poll()
            poller.register(self.stdout, select.POLLIN)
            events = poller.poll(100)
            ready = [fd for fd, event in events if event & select.POLLIN]
            if ready:
                char = os.read(self.stdout.fileno(), 1)
                line += char
                if char == b"\n":
                    break
        if self.stop_event.is_set():
            raise RuntimeError("stopped")
        return line

    def recv_response(self) -> Any:
        """
        Recives a message.

        :return: a message
        """
        with self.read_lock:
            message_size = None
            while True:
                line = self._nonblocking_readline()

                if not line:
                    # server quit
                    return None
                line = line.decode("utf-8")
                if not line.endswith("\r\n"):
                    raise ResponseError(
                        ErrorCodes.ParseError, "Bad header: missing newline"
                    )
                # remove the "\r\n"
                line = line[:-2]
                if line == "":
                    # done with the headers
                    break
                elif line.startswith(LEN_HEADER):
                    line = line[len(LEN_HEADER) :]
                    if not line.isdigit():
                        raise ResponseError(
                            ErrorCodes.ParseError, "Bad header: size is not int"
                        )
                    message_size = int(line)
                elif line.startswith(TYPE_HEADER):
                    # nothing todo with type for now.
                    pass
                else:
                    raise ResponseError(
                        ErrorCodes.ParseError, "Bad header: unkown header"
                    )
            if not message_size:
                raise ResponseError(ErrorCodes.ParseError, "Bad header: missing size")

            jsonrpc_res = os.read(self.stdout.fileno(), message_size).decode("utf-8")
            return json.loads(jsonrpc_res)