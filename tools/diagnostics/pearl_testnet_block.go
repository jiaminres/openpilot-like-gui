// Read a single public V4 block independently of initial node sync. Build
// this file inside the pinned official Pearl Go module (see the handbook).
// stdout contains only wire hex, for pearl_verify_block. No credentials,
// transactions or local model data are needed or sent.
package main

import (
	"bytes"
	"encoding/hex"
	"flag"
	"fmt"
	"log"
	"net"
	"os"
	"time"

	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/v2transport"
	"github.com/pearl-research-labs/pearl/node/wire"
)

const (
	anchor     = 149709
	anchorHash = "7f38d2fd63a6be2f72e893694a4a5c022ff29f25d3bfff7c79e7c677393eaa06"
	first      = 150283
	obsolete   = "764f8c01eef28c2df5ee31fe3942b9ed8ac5d5863801fe0bdd40b04310b45b93"
)

func must(err error) {
	if err != nil {
		log.Fatal(err)
	}
}

func send(p *v2transport.Peer, msg wire.Message) {
	var b bytes.Buffer
	_, err := wire.WriteV2MessageN(&b, msg, wire.ProtocolVersion, wire.LatestEncoding)
	must(err)
	_, _, err = p.V2EncPacket(b.Bytes(), nil, false)
	must(err)
}

func read(p *v2transport.Peer, name string) wire.Message {
	for i := 0; i < 24; i++ {
		plain, err := p.V2ReceivePacket(nil)
		must(err)
		msg, _, err := wire.ReadV2MessageN(plain, wire.ProtocolVersion, wire.LatestEncoding)
		must(err)
		if msg.Command() == name {
			return msg
		}
		switch m := msg.(type) {
		case *wire.MsgPing:
			send(p, wire.NewMsgPong(m.Nonce))
		case *wire.MsgNotFound:
			log.Fatal("block not available")
		}
	}
	log.Fatal("expected response not received")
	return nil
}

func main() {
	n := flag.Int("peer", 1, "observed testnet2 DNS seed index (1, 2 or 3)")
	height := flag.Int("height", first, "testnet2 height to verify")
	parent := flag.Bool("parent", false, "also emit the parent for an offline GPU replay")
	flag.Parse()
	hosts := []string{"8.235.47.65", "35.233.220.13", "104.206.236.126"}
	if *n < 1 || *n > len(hosts) || *height < first || *height > anchor+20000 {
		log.Fatal("unsupported peer or height")
	}
	addr := hosts[*n-1]
	conn, err := net.DialTimeout("tcp", addr+":44112", 10*time.Second)
	must(err)
	defer conn.Close()
	must(conn.SetDeadline(time.Now().Add(160 * time.Second)))
	p := v2transport.NewPeer()
	p.UseReadWriter(conn)
	must(p.InitiateV2Handshake(0))
	must(p.CompleteHandshake(true, nil, v2transport.PearlNet(wire.TestNet2)))
	me := wire.NewNetAddressIPPort(net.IPv4zero, 0, 0)
	you := wire.NewNetAddressIPPort(net.ParseIP(addr), 44112, wire.SFNodeNetwork)
	nonce, err := wire.RandomUint64()
	must(err)
	version := wire.NewMsgVersion(me, you, nonce, anchor)
	version.DisableRelayTx = true
	version.Services = wire.SFNodeWitness
	must(version.AddUserAgent("GuiPilot", "0.1"))
	send(p, version)
	remote := read(p, wire.CmdVersion).(*wire.MsgVersion)
	if remote.ProtocolVersion != 2 || remote.LastBlock < int32(*height) {
		log.Fatal("unsupported chain tip")
	}
	send(p, wire.NewMsgSendAddrV2())
	send(p, wire.NewMsgVerAck())
	read(p, wire.CmdVerAck)
	hash, err := chainhash.NewHashFromStr(anchorHash)
	must(err)
	hashes := []chainhash.Hash{*hash}
	for page := 0; page < 40 && anchor+len(hashes) <= *height; page++ {
		request := wire.NewMsgGetBlocks(&chainhash.Hash{})
		must(request.AddBlockLocatorHash(&hashes[len(hashes)-1]))
		send(p, request)
		batch := read(p, wire.CmdInv).(*wire.MsgInv).InvList
		// Single announcements may be interleaved with a locator reply.
		for tries := 0; len(batch) == 1 && tries < 3; tries++ {
			batch = read(p, wire.CmdInv).(*wire.MsgInv).InvList
		}
		if len(batch) < 1 || len(batch) > 500 {
			log.Fatal("invalid inventory length")
		}
		for _, item := range batch {
			if item.Type != wire.InvTypeBlock {
				log.Fatal("not a block inventory")
			}
			hashes = append(hashes, item.Hash)
		}
	}
	if anchor+len(hashes) <= *height {
		log.Fatal("missing block")
	}
	fork := hashes[first-anchor].String()
	if fork == obsolete || fork != "f4d3bef93c4717fceef87fe7390290069fa7ed88e2f7ba17407f6e70cdf27889" {
		log.Fatal("obsolete or unrecognized testnet2 branch")
	}
	want := hashes[*height-anchor]
	fmt.Fprintf(os.Stderr, "first_v4=%s height=%d hash=%s\n", fork, *height, want.String())
	for i := *height - anchor; i >= *height-anchor-1; i-- {
		req := wire.NewMsgGetData()
		must(req.AddInvVect(wire.NewInvVect(wire.InvTypeWitnessBlock, &hashes[i])))
		send(p, req)
		block := read(p, wire.CmdBlock).(*wire.MsgBlock)
		if block.BlockHash() != hashes[i] || block.BlockHeader().PrevBlock != hashes[i-1] {
			log.Fatal("block does not match inventory")
		}
		if len(block.Transactions) == 0 || len(block.Transactions[0].TxIn) == 0 {
			log.Fatal("missing coinbase")
		}
		script := block.Transactions[0].TxIn[0].SignatureScript
		if len(script) < 4 || script[0] != 3 {
			log.Fatal("missing BIP34 height")
		}
		actual := int(script[1]) | int(script[2])<<8 | int(script[3])<<16
		if actual != anchor+i {
			log.Fatalf("unexpected coinbase height: %d", actual)
		}
		fmt.Fprintf(os.Stderr, "coinbase_height=%d parent=%s\n", actual, block.BlockHeader().PrevBlock.String())
		var buf bytes.Buffer
		must(block.Serialize(&buf))
		fmt.Println(hex.EncodeToString(buf.Bytes()))
		if !*parent {
			break
		}
	}
}
