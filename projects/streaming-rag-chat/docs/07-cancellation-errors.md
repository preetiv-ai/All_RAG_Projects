# Stopping and errors

## The stop button
A stop button should cancel the work, not just hide it. The browser aborts the fetch, the server notices that the client disconnected, and the server closes its own request to the model. If the server keeps reading from the model, you still pay for tokens that nobody will see.

## Errors after the stream starts
The HTTP status is sent before the first token. If the model fails halfway through, the status is already 200 and cannot change. Send the failure as its own SSE event, and have the interface show it beside the partial answer.

## Knowing the answer is complete
A dropped connection can look like a finished answer. Send an explicit "done" event at the end. If the stream closes without one, the interface should say that the answer was cut off.

## Rate limits and retries
Retry only before the first token has been shown. After that, a retry would write a second, different answer below the first one.
