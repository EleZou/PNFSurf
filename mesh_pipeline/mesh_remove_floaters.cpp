// Derived from mesh_components_lowmem.cpp: keep every edge-connected component >= min_faces.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <vector>
using namespace std;
namespace fs=std::filesystem;
void require(bool v, const string& s) { if(!v) throw runtime_error(s); }
struct Edge { uint64_t key; uint32_t face; uint32_t pad=0; };
struct Header { uint32_t nv=0,nf=0; size_t stride=0,offset=0; vector<string> lines; };
Header header(ifstream& in) {
 Header h; string s,element;
 while(getline(in,s)) {
  h.lines.push_back(s);
  if(s=="end_header") break;
  istringstream ss(s); string tag,a,b; ss>>tag>>a>>b;
  if(tag=="format") require(a=="binary_little_endian","Unsupported PLY format");
  if(tag=="element") { element=a; if(a=="vertex")h.nv=stoul(b); else if(a=="face")h.nf=stoul(b); else throw runtime_error("Unexpected element"); }
  if(tag=="property" && element=="vertex") {
   if(a=="float"||a=="int"||a=="uint")h.stride+=4;
   else if(a=="double")h.stride+=8;
   else if(a=="uchar"||a=="char")h.stride+=1;
   else throw runtime_error("Unsupported vertex type");
  }
  if(tag=="property" && element=="face") require(s=="property list uchar int vertex_indices" || s=="property list uchar uint vertex_indices","Unsupported faces");
 }
 h.offset=in.tellg(); require(h.nv&&h.nf&&h.stride,"Empty mesh"); return h;
}
array<uint32_t,3> triangle(ifstream& in,uint32_t nv) {
 char b[13]; in.read(b,13); require(bool(in)&&uint8_t(b[0])==3,"Invalid triangle");
 array<uint32_t,3> f; memcpy(f.data(),b+1,12);
 for(auto v:f)require(v<nv,"Invalid vertex index"); return f;
}
uint32_t root(vector<uint32_t>&p,uint32_t a) { while(p[a]!=a){p[a]=p[p[a]];a=p[a];}return a; }
void unite(vector<uint32_t>&p,vector<uint8_t>&rank,uint32_t a,uint32_t b) {
 a=root(p,a);b=root(p,b);if(a==b)return;
 if(rank[a]<rank[b])swap(a,b);p[b]=a;if(rank[a]==rank[b])rank[a]++;
}
struct Item { Edge e; size_t run; bool operator>(const Item&b)const{return e.key>b.e.key;} };
int main(int argc,char**argv) { try {
 require(argc==5,"Usage: input output temporary_directory min_faces");
 const uint32_t min_faces=stoul(argv[4]); require(min_faces>0,"min_faces must be positive");
 fs::path input=argv[1],output=argv[2],work=argv[3]; require(!fs::exists(output),"Output exists");fs::create_directories(work);
 ifstream in(input,ios::binary);auto h=header(in);
 require(fs::file_size(input)==h.offset+uint64_t(h.nv)*h.stride+uint64_t(h.nf)*13,"Unexpected PLY size");
 cout<<"INPUT "<<h.nv<<" vertices "<<h.nf<<" faces"<<endl;
 in.seekg(h.offset+uint64_t(h.nv)*h.stride);
 vector<Edge> edges;edges.reserve(3000000);vector<fs::path> runs;
 auto flush=[&](){
  sort(edges.begin(),edges.end(),[](const Edge&a,const Edge&b){return a.key<b.key;});
  fs::path path=work/(to_string(runs.size())+".edges");ofstream f(path,ios::binary);
  f.write(reinterpret_cast<char*>(edges.data()),edges.size()*sizeof(Edge));require(bool(f),"Edge write failed");
  runs.push_back(path);edges.clear();
 };
 for(uint32_t i=0;i<h.nf;i++) {
  auto f=triangle(in,h.nv);
  for(int j=0;j<3;j++){uint32_t a=f[j],b=f[(j+1)%3];if(a>b)swap(a,b);edges.push_back({(uint64_t(a)<<32)|b,i,0});}
  if(edges.size()>=3000000)flush();
 }
 if(!edges.empty())flush();vector<Edge>().swap(edges);
 cout<<"SORTED "<<runs.size()<<" edge runs"<<endl;
 vector<uint32_t> parent(h.nf);iota(parent.begin(),parent.end(),0);vector<uint8_t> rank(h.nf,0);
 vector<ifstream> streams;streams.reserve(runs.size());priority_queue<Item,vector<Item>,greater<Item>> queue;
 for(size_t i=0;i<runs.size();i++){streams.emplace_back(runs[i],ios::binary);Edge e;if(streams[i].read((char*)&e,sizeof(e)))queue.push({e,i});}
 uint64_t last=UINT64_MAX;uint32_t face=0;
 while(!queue.empty()){
  auto x=queue.top();queue.pop();if(x.e.key==last)unite(parent,rank,face,x.e.face);else{last=x.e.key;face=x.e.face;}
  Edge next;if(streams[x.run].read((char*)&next,sizeof(next)))queue.push({next,x.run});
 }
 streams.clear();for(auto&path:runs)fs::remove(path);vector<uint8_t>().swap(rank);
 vector<uint32_t> counts(h.nf,0),first(h.nf,UINT32_MAX);
 for(uint32_t i=0;i<h.nf;i++){auto r=root(parent,i);parent[i]=r;counts[r]++;first[r]=min(first[r],i);}
 vector<uint32_t> ids;for(uint32_t i=0;i<h.nf;i++)if(counts[i])ids.push_back(i);
 size_t components=ids.size();sort(ids.begin(),ids.end(),[&](auto a,auto b){return counts[a]!=counts[b]?counts[a]>counts[b]:first[a]<first[b];});
 const auto largest=counts[ids.front()];
 const auto cutoff=min(min_faces,largest);
 ids.erase(remove_if(ids.begin(),ids.end(),[&](auto id){return counts[id]<cutoff;}),ids.end());
 vector<uint8_t> selected(h.nf,0);uint64_t kept_faces=0;
 for(auto id:ids){selected[id]=1;kept_faces+=counts[id];}
 vector<uint32_t> map(h.nv,UINT32_MAX);vector<uint8_t> keep(h.nf,0);
 in.clear();in.seekg(h.offset+uint64_t(h.nv)*h.stride);
 for(uint32_t i=0;i<h.nf;i++){auto f=triangle(in,h.nv);if(selected[parent[i]]){keep[i]=1;for(auto v:f)map[v]=0;}}
 uint32_t kept_vertices=0;for(auto&v:map)if(v==0)v=kept_vertices++;
 cout<<"COMPONENTS "<<components<<" -> "<<ids.size()<<" FACES "<<kept_faces<<endl;
 fs::path tmp=output.string()+".partial";ofstream out(tmp,ios::binary);
 for(auto&s:h.lines){if(s.rfind("element vertex ",0)==0)out<<"element vertex "<<kept_vertices<<'\n';else if(s.rfind("element face ",0)==0)out<<"element face "<<kept_faces<<'\n';else out<<s<<'\n';}
 in.clear();in.seekg(h.offset);vector<char> vertex(h.stride);
 for(uint32_t i=0;i<h.nv;i++){in.read(vertex.data(),h.stride);if(map[i]!=UINT32_MAX)out.write(vertex.data(),h.stride);}
 for(uint32_t i=0;i<h.nf;i++){auto f=triangle(in,h.nv);if(keep[i]){char n=3;out.write(&n,1);for(auto v:f){auto mapped=map[v];out.write((char*)&mapped,4);}}}
 out.close();require(bool(out),"Output write failed");
 // Verify every retained vertex record and every triangle against its source.
 ifstream check(tmp,ios::binary);auto ch=header(check);require(ch.nv==kept_vertices&&ch.nf==kept_faces,"Count mismatch");
 require(fs::file_size(tmp)==ch.offset+uint64_t(ch.nv)*ch.stride+uint64_t(ch.nf)*13,"Output size mismatch");
 in.clear();in.seekg(h.offset);vector<char> actual(h.stride);
 for(uint32_t i=0;i<h.nv;i++){in.read(vertex.data(),h.stride);if(map[i]!=UINT32_MAX){check.read(actual.data(),h.stride);require(actual==vertex,"Vertex attributes changed");}}
 uint64_t verified=0;for(uint32_t i=0;i<h.nf;i++){auto f=triangle(in,h.nv);if(keep[i]){auto actual_face=triangle(check,ch.nv);for(int j=0;j<3;j++)require(actual_face[j]==map[f[j]],"Triangle mismatch");verified++;}}
 require(verified==kept_faces,"Missing faces");check.close();fs::rename(tmp,output);
 ofstream meta(output.string()+".json");
 meta<<"{\"status\":\"verified\",\"input_vertices\":"<<h.nv<<",\"input_faces\":"<<h.nf<<",\"input_components\":"<<components<<",\"output_vertices\":"<<kept_vertices<<",\"output_faces\":"<<kept_faces<<",\"retained_components\":"<<ids.size()<<",\"component_face_counts\":[";
 for(size_t i=0;i<min(ids.size(),size_t(100));i++){if(i)meta<<',';meta<<counts[ids[i]];}meta<<"]}\n";
 cout<<"VERIFIED "<<output<<endl;
 }catch(exception&e){cerr<<e.what()<<endl;return 1;} }
