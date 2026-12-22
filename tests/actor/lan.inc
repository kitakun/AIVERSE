// LAN mode (hook 8): host selection and the default label rules, on a synthetic host list (no sockets).
void lanSelection() {
    using Host=actor::LanHostCandidate;
    // Project client extensions (AIVERSE_NATIVE_MODULES) are linked into this binary too: test the engine defaults without them.
    const auto projectExtensions=actor::detail::clientExtensionRegistry();
    actor::detail::clientExtensionRegistry().clear();
    // Defaults with no client extension: "open" is joinable, anything else (and empty) is not.
    CHECK(actor::lanLabelNow()=="open");
    CHECK(actor::lanAcceptsLabel("open")&&!actor::lanAcceptsLabel("")&&!actor::lanAcceptsLabel("raid")&&!actor::lanAcceptsLabel("Open"));
    CHECK(!actor::chooseLanHost({}));
    CHECK(!actor::chooseLanHost({{"192.168.1.5:27100","raid",1},{"192.168.1.6:27100","",2}}));          // none accepting: host yourself
    // Lowest address wins, numerically (10 < 9 as text), skipping rejected labels.
    std::vector<Host> hosts{{"192.168.1.20:27100","open",1},{"192.168.1.3:27100","raid",2},{"192.168.1.9:27100","open",3},{"192.168.1.4:27100","",4}};
    CHECK(actor::chooseLanHost(hosts)==std::optional<std::string>("192.168.1.9:27100"));
    std::reverse(hosts.begin(),hosts.end());CHECK(actor::chooseLanHost(hosts)==std::optional<std::string>("192.168.1.9:27100"));   // order of the list is irrelevant
    // Same address: lowest port, then earliest seen.
    CHECK(actor::chooseLanHost({{"10.0.0.2:27200","open",1},{"10.0.0.2:27100","open",5}})==std::optional<std::string>("10.0.0.2:27100"));
    CHECK(actor::chooseLanHost({{"10.0.0.2:27100","open",9},{"10.0.0.2:27100","open",4}})==std::optional<std::string>("10.0.0.2:27100"));
    // The caller can pass its own rule; the extension hooks feed the defaults.
    CHECK(actor::chooseLanHost({{"10.0.0.1:27100","open",1},{"10.0.0.2:27100","raid",2}},[](std::string_view l){return l=="raid";})==std::optional<std::string>("10.0.0.2:27100"));
    actor::ActorClientExtension e;e.name="lan-test";e.lanLabel=[]{return std::string("lobby:open");};e.lanAccepts=[](std::string_view l){return l.rfind("lobby:",0)==0;};
    actor::registerActorClientExtension(e);
    CHECK(actor::lanLabelNow()=="lobby:open");
    CHECK(actor::lanAcceptsLabel("lobby:open")&&!actor::lanAcceptsLabel("open")&&!actor::lanAcceptsLabel(""));
    CHECK(actor::chooseLanHost({{"10.0.0.1:27100","open",1},{"10.0.0.7:27100","lobby:open",2}})==std::optional<std::string>("10.0.0.7:27100"));
    e.lanLabel=[]{return std::string();};actor::registerActorClientExtension(e);CHECK(actor::lanLabelNow().empty());          // empty = stop advertising
    actor::detail::clientExtensionRegistry().clear();
    CHECK(actor::lanLabelNow()=="open");
    actor::detail::clientExtensionRegistry()=projectExtensions;
    std::puts("actor LAN host selection passed");
}
