// opensourcepiiredactor.com (and www.) -> https://pii.agnost.ai, keeping path and query.
export default {
  fetch(request) {
    const { pathname, search } = new URL(request.url);
    return Response.redirect(`https://pii.agnost.ai${pathname}${search}`, 301);
  },
};
