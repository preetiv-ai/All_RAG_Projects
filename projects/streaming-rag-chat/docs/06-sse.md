# Server-Sent Events

## The format
Server-Sent Events (SSE) is a text format for sending a stream of messages over one HTTP response. The content type is text/event-stream. Each message has lines such as "event: token" and "data: ...", and a blank line ends the message.

## SSE compared with WebSockets
SSE goes one way, from server to browser. WebSockets go both ways. A chat answer only needs the server to send, so SSE is enough, and it works over ordinary HTTP with ordinary authentication and logging. Choose WebSockets when both sides must send at any moment, such as in live voice or shared editing.

## EventSource and fetch
The browser's EventSource object reads SSE and reconnects by itself, but it can only make GET requests and cannot set custom headers. A chat request usually needs a POST body. In that case, use fetch and read response.body as a stream, then parse the events yourself.

## Network chunks are not messages
One network read can contain half an event, or several events. A parser must keep the unfinished part in a buffer until a blank line arrives. Decode bytes with a streaming text decoder, because one character can also be split between two reads.

## Keep-alive comments
A line that starts with a colon is a comment, and the browser ignores it. Servers send a comment every few seconds so that proxies do not close a quiet connection.
