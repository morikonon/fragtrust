# dosfstools + mtools for `fragtrust case-build` on a machine without them (macOS); see docs/case_study_mac.md.
FROM alpine:3.20
RUN apk add --no-cache dosfstools mtools
