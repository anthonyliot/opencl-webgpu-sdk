#pragma once

namespace clwebgpu {
// One owner per Wasm instance. Only that owner can initiate the Asyncify drain.
class Lifecycle {
public:
    enum class State { initial, active, retiring, closed, failed };
    bool start() {
        if (state_ != State::initial) return false;
        state_ = State::active;
        return true;
    }
    bool active() const { return state_ == State::active; }
    State state() const { return state_; }
    template<class Drain, class Notify>
    bool close(Drain drain, Notify notify) {
        if (!active()) return state_ == State::closed;
        state_ = State::retiring;
        const bool clean = drain();
        state_ = clean ? State::closed : State::failed;
        notify(clean);
        return clean;
    }
private:
    State state_ = State::initial;
};
}
